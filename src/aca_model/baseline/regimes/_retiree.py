"""Regime transitions and builder for retiree HIS regimes.

Retiree regimes: agents with employer-sponsored retiree health insurance.
Categorically (SSI-) Medicaid-eligible agents are overridden to nongroup; the
ACA Medicaid expansion leaves employer coverage untouched.
"""

from collections.abc import Callable

import jax.numpy as jnp
from lcm import ByAge, Regime
from lcm.regime import FunctionEntry
from lcm.solvers import DCEGM, NBEGM
from lcm.typing import (
    Age,
    BoolND,
    DiscreteAction,
    DiscreteState,
    FloatND,
    FunctionName,
    IntND,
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
    ng: frozendict[str, int],
    *,
    ages: tuple[int, ...],
) -> Callable[..., FloatND]:
    """Create transition for canwork retiree regimes.

    Before 65, a household that does not work and is disabled next period
    holds disability Medicare. Categorically (SSI-) Medicaid-eligible
    agents are overridden to
    nongroup targets.
    """

    def transition(
        age: Age,
        period: Period,
        health: DiscreteState,
        labor_supply: DiscreteAction,
        is_ssi_eligible: BoolND,
        survival_probs: FloatND,
        prob_disabled_next: FloatND,
    ) -> FloatND:
        del age  # Keep the legacy signature; period owns the clock lookup.
        next_age = next_model_age(period, ages=ages)

        def target(mc_next: bool) -> IntND:
            own_target = select_target_for_age(
                next_age, mc_next, own, final_age=ages[-1]
            )
            ng_target = select_target_for_age(next_age, mc_next, ng, final_age=ages[-1])
            return jnp.where(is_ssi_eligible, ng_target, own_target)

        return build_regime_probs_with_di_medicare(
            target_dimc=target(True),
            target_nomc=target(False),
            prob_dimc=prob_di_medicare_next(
                labor_supply, prob_disabled_next[period, health]
            ),
            survival=survival_probs[period, health],
        )

    return transition


def _make_transition_forcedout(
    gets_medicare: bool,
    own: frozendict[str, int],
    ng: frozendict[str, int],
    *,
    ages: tuple[int, ...],
) -> Callable[..., FloatND]:
    """Create transition for forcedout retiree regimes.

    No labor supply action. Categorically (SSI-) Medicaid-eligible agents are
    overridden to nongroup.
    """

    def transition(
        age: Age,
        period: Period,
        health: DiscreteState,
        is_ssi_eligible: BoolND,
        survival_probs: FloatND,
    ) -> FloatND:
        del age  # Keep the legacy signature; period owns the clock lookup.
        sp = survival_probs[period, health]
        next_age = next_model_age(period, ages=ages)
        target = select_target_for_age(next_age, gets_medicare, own, final_age=ages[-1])
        ng_ssi = select_target_for_age(next_age, gets_medicare, ng, final_age=ages[-1])
        target = jnp.where(is_ssi_eligible, ng_ssi, target)
        return build_regime_probs(target, sp)

    return transition


def _build_functions(
    spec: RegimeSpec, *, subtract_bill: bool = False
) -> frozendict[FunctionName, FunctionEntry]:
    """Build functions dict for a retiree regime."""
    can_work = spec.canwork == "canwork"
    functions = dict(build_common_functions(spec, subtract_bill=subtract_bill))

    functions["ss_benefit"] = select_ss_benefit(spec)

    # his and crossed_oamc_threshold are fixed params (constants per regime),
    # not DAG functions. pylcm resolves them from the params dict.

    functions["hic_premium"] = (
        health_insurance.premium_insured
        if can_work
        else health_insurance.premium_retired
    )
    functions.update(build_pension_functions(spec))

    return frozendict(functions)


def build_law(name: str, *, ages: tuple[int, ...]) -> ByAge:
    """Build the retiree regime's per-target transition probabilities by source age.

    `ages` is the model's age grid; the final age is the first at which everybody
    is dead.
    """
    spec = REGIME_SPECS[name]
    gets_mc = spec.mc != "nomc"
    own, ng = make_targets(name)
    if spec.canwork == "canwork":
        transition_func = _make_transition_canwork(own, ng, ages=ages)
    else:
        transition_func = _make_transition_forcedout(gets_mc, own, ng, ages=ages)
    return build_regime_transition(
        spec=spec, transition_func=transition_func, target_groups=(own, ng), ages=ages
    )


def build_regime(
    name: str,
    grids: Grids,
    *,
    dcegm_solver: DCEGM | None = None,
    nbegm_solver: NBEGM | None = None,
) -> Regime:
    """Build a retiree regime."""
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
    if nbegm_solver is not None:
        # NBEGM's solver contract is stated per regime: it reads the budget in
        # savings form off `resources` and the post-decision node off
        # `savings`, neither of which the brute-force build needs.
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
    )
