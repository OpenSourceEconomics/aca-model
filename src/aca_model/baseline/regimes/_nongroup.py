"""Regime transitions and builder for nongroup HIS regimes.

Nongroup regimes: agents purchasing individual-market health insurance.
Already nongroup, so no SSI/Medicaid override needed for HIS transitions.
"""

from collections.abc import Callable

from lcm import ByAge, Regime
from lcm.regime import ConstraintEntry, FunctionEntry
from lcm.solvers import DCEGM, NBEGM
from lcm.typing import (
    Age,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    Period,
)

from aca_model.baseline import health_insurance
from aca_model.baseline.regimes._common import (
    REGIME_SPECS,
    Grids,
    RegimeSpec,
    build_actions,
    build_alive_regime,
    build_common_functions,
    build_nbegm_functions,
    build_pension_functions,
    build_regime_probs,
    build_regime_probs_with_di_medicare,
    build_regime_transition,
    build_state_transitions,
    build_states,
    make_targets,
    next_model_age,
    prob_di_medicare_next,
    select_ss_benefit,
    select_target_for_age,
)


def _make_transition_canwork(
    own: frozendict[str, int],
    *,
    ages: tuple[int, ...],
) -> Callable[..., FloatND]:
    """Create transition for canwork nongroup regimes.

    Already nongroup — no SSI override needed. Before 65, a household that
    does not work and is disabled next period holds disability Medicare.
    """

    def transition(
        age: Age,
        period: Period,
        health: DiscreteState,
        labor_supply: DiscreteAction,
        survival_probs: FloatND,
        prob_disabled_next: FloatND,
    ) -> FloatND:
        del age  # Keep the legacy signature; period owns the clock lookup.
        return build_regime_probs_with_di_medicare(
            target_dimc=select_target_for_age(
                next_model_age(period, ages=ages), True, own, final_age=ages[-1]
            ),
            target_nomc=select_target_for_age(
                next_model_age(period, ages=ages), False, own, final_age=ages[-1]
            ),
            prob_dimc=prob_di_medicare_next(
                labor_supply, prob_disabled_next[period, health]
            ),
            survival=survival_probs[period, health],
        )

    return transition


def _make_transition_forcedout(
    gets_medicare: bool,
    own: frozendict[str, int],
    *,
    ages: tuple[int, ...],
) -> Callable[..., FloatND]:
    """Create transition for forcedout nongroup regimes.

    Simplest transition: no labor supply, no SSI override. Gets Medicare
    based on regime constant.
    """

    def transition(
        age: Age,
        period: Period,
        health: DiscreteState,
        survival_probs: FloatND,
    ) -> FloatND:
        del age  # Keep the legacy signature; period owns the clock lookup.
        target = select_target_for_age(
            next_model_age(period, ages=ages), gets_medicare, own, final_age=ages[-1]
        )
        return build_regime_probs(target, survival_probs[period, health])

    return transition


def _build_functions(
    spec: RegimeSpec, *, subtract_bill: bool = False
) -> frozendict[FunctionName, FunctionEntry]:
    """Build functions dict for a nongroup regime."""
    can_work = spec.canwork == "canwork"
    functions = dict(build_common_functions(spec, subtract_bill=subtract_bill))

    functions["ss_benefit"] = select_ss_benefit(spec)

    # his and crossed_oamc_threshold are fixed params (constants per regime),
    # not DAG functions. pylcm resolves them from the params dict.

    if _has_buy_private(spec):
        functions["plan_premium"] = health_insurance.premium
        functions["private_premium_intercept"] = (
            health_insurance.private_premium_intercept
        )
    elif can_work:
        functions["plan_premium"] = health_insurance.premium_insured
    else:
        functions["plan_premium"] = health_insurance.premium_retired
    # Medicaid-eligible households pay no premium: Medicaid replaces private
    # cover and pays the Medicare premium.
    functions["hic_premium"] = health_insurance.medicaid_adjusted_premium

    functions.update(build_pension_functions(spec))

    return frozendict(functions)


def _has_buy_private(spec: RegimeSpec) -> bool:
    return spec.his == "nongroup" and spec.mc == "nomc"


def build_constraints(
    spec: RegimeSpec,
) -> frozendict[FunctionName, ConstraintEntry]:
    """Build the regime's choice constraints.

    Where private cover is a choice, it is feasible only if its premium is
    paid in full (`private_cover_paid_in_full`).
    """
    if _has_buy_private(spec):
        return frozendict(
            {"private_cover_paid_in_full": health_insurance.private_cover_paid_in_full}
        )
    return frozendict()


def build_law(name: str, *, ages: tuple[int, ...]) -> ByAge:
    """Build the nongroup regime's per-target transition probabilities by source age.

    `ages` is the model's age grid; the final age is the first at which everybody
    is dead.
    """
    spec = REGIME_SPECS[name]
    gets_mc = spec.mc != "nomc"
    own, _ng = make_targets(name)
    if spec.canwork == "canwork":
        transition_func = _make_transition_canwork(own, ages=ages)
    else:
        transition_func = _make_transition_forcedout(gets_mc, own, ages=ages)
    return build_regime_transition(
        spec=spec, transition_func=transition_func, target_groups=(own,), ages=ages
    )


def build_regime(
    name: str,
    grids: Grids,
    *,
    dcegm_solver: DCEGM | None = None,
    nbegm_solver: NBEGM | None = None,
) -> Regime:
    """Build a nongroup regime."""
    spec = REGIME_SPECS[name]
    states = build_states(spec, grids)

    egm_solver = dcegm_solver if dcegm_solver is not None else nbegm_solver
    state_solver = (
        "brute_force"
        if egm_solver is None
        else ("nbegm" if nbegm_solver is not None else "dcegm")
    )
    functions = _build_functions(
        spec, subtract_bill=grids.grid_config.subtract_hcc_bill
    )
    # The EGM solvers reject constraints that read the continuous state, which
    # the private-cover constraint does through `premium_default`.
    constraints = build_constraints(spec) if egm_solver is None else frozendict()
    if nbegm_solver is not None:
        # NBEGM solves only this regime, so its solver-contract functions are
        # regime-level here rather than broadcast model-wide. The broadcast
        # borrowing constraint stays: the EGM solve enforces the limit through
        # the savings grid's lower bound, but forward simulation re-decides
        # consumption by an argmax over the consumption grid and needs the
        # explicit feasibility mask.
        functions |= build_nbegm_functions()
    return build_alive_regime(
        egm_solver=egm_solver,
        states=states,
        state_transitions=build_state_transitions(
            spec,
            solver=state_solver,
            subtract_bill=grids.grid_config.subtract_hcc_bill,
        ),
        actions=build_actions(spec, grids),
        functions=functions,
        constraints=constraints,
    )
