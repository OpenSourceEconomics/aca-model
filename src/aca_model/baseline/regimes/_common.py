"""Shared definitions and spec-driven builders for all regime types.

Contains RegimeId, REGIME_SPECS, grid constants, state/action builders, and
build_common_functions. No policy logic, no HIS-specific conditionals.
"""

import functools
import itertools
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import jax.numpy as jnp
import numpy as np
from jax.typing import ArrayLike
from lcm import (
    AdditiveShockTransition,
    ByAge,
    DiscreteGrid,
    GridBreakpoint,
    InitialNodes,
    IrregSpacedGrid,
    LinSpacedGrid,
    NormalIIDProcess,
    Phased,
    PiecewiseLinSpacedGrid,
    Regime,
    RouwenhorstAR1Process,
    StochasticTransition,
    categorical,
    fixed_transition,
)
from lcm.consumption_savings_regime import (
    ConsumptionSavingsRegime,
    LiquidMargin,
    post_decision_lower_bound,
)
from lcm.regime import (
    ActionEntry,
    ConstraintEntry,
    FunctionEntry,
    StateEntry,
    StateTransitionEntry,
)
from lcm.solvers import OneMarginSolver
from lcm.typing import (
    ActionName,
    BoolND,
    FloatND,
    FunctionName,
    IntND,
    Period,
    RegimeName,
    ScalarInt,
    StateName,
)

from aca_model.agent import (
    assets_and_income,
    health,
    labor_market,
    preferences,
)
from aca_model.agent.health import Health, HealthWithDisability
from aca_model.agent.labor_market import LaborSupply, LaggedLaborSupply, SpousalIncome
from aca_model.baseline import health_insurance
from aca_model.baseline.health_insurance import BuyPrivate
from aca_model.config import MODEL_AGES, MODEL_CONFIG, GridConfig
from aca_model.environment import pensions, social_security, taxes
from aca_model.environment.social_security import ClaimedSS
from aca_model.typing import WageParams

type SolverName = Literal["brute_force", "dcegm", "nbegm"]

# The liquid Euler margin every EGM-solved ACA regime shares. `resources` is
# post-transfer cash-on-hand (`max(cash_on_hand, floor)`) and `savings` is the
# post-decision assets node; both are supplied by the savings-form rewiring in
# `build_dcegm_functions` / `build_nbegm_functions`, so the margin is
# declarable only on a regime that carries them.
ACA_LIQUID_MARGIN = LiquidMargin(
    state="assets",
    action="consumption_dollars",
    resources="resources",
    post_decision_state="savings",
)


def build_alive_regime(
    *,
    egm_solver: OneMarginSolver | None,
    states: frozendict[StateName, StateEntry],
    state_transitions: frozendict[StateName, StateTransitionEntry],
    actions: frozendict[ActionName, ActionEntry],
    functions: frozendict[FunctionName, FunctionEntry],
    constraints: frozendict[FunctionName, ConstraintEntry] = frozendict(),
) -> Regime:
    """Build one alive regime, declaring the liquid margin when EGM solves it.

    A brute-force regime has no `resources` or `savings` node to name, so it
    stays a plain `Regime`. An EGM-solved regime owns the four margin names
    and hands them to the solver, which takes numerical configuration only.
    """
    if egm_solver is None:
        return Regime(
            states=states,
            state_transitions=state_transitions,
            actions=actions,
            functions=functions,
            constraints=constraints,
        )
    return ConsumptionSavingsRegime(
        solver=egm_solver,
        liquid=ACA_LIQUID_MARGIN,
        states=states,
        state_transitions=state_transitions,
        actions=actions,
        functions=functions,
        constraints=constraints,
    )


@categorical(ordered=False)
class RegimeId:
    retiree_nomc_inelig_canwork: ScalarInt
    tied_nomc_inelig_canwork: ScalarInt
    nongroup_nomc_inelig_canwork: ScalarInt
    retiree_dimc_inelig_canwork: ScalarInt
    nongroup_dimc_inelig_canwork: ScalarInt
    retiree_nomc_choose_canwork: ScalarInt
    tied_nomc_choose_canwork: ScalarInt
    nongroup_nomc_choose_canwork: ScalarInt
    retiree_dimc_choose_canwork: ScalarInt
    nongroup_dimc_choose_canwork: ScalarInt
    retiree_oamc_choose_canwork: ScalarInt
    tied_oamc_choose_canwork: ScalarInt
    nongroup_oamc_choose_canwork: ScalarInt
    retiree_oamc_forced_canwork: ScalarInt
    tied_oamc_forced_canwork: ScalarInt
    nongroup_oamc_forced_canwork: ScalarInt
    retiree_oamc_forced_forcedout: ScalarInt
    nongroup_oamc_forced_forcedout: ScalarInt
    dead: ScalarInt


@dataclass(frozen=True, kw_only=True)
class RegimeSpec:
    """Structural decomposition of a regime: (HIS, Medicare, SS, work) axes."""

    his: Literal["retiree", "tied", "nongroup"]
    mc: Literal["nomc", "dimc", "oamc"]
    ss: Literal["inelig", "choose", "forced"]
    canwork: Literal["canwork", "forcedout"]


# {his}_{mc}_{ss}_{canwork}
REGIME_SPECS: frozendict[RegimeName, RegimeSpec] = frozendict(
    {
        "retiree_nomc_inelig_canwork": RegimeSpec(
            his="retiree", mc="nomc", ss="inelig", canwork="canwork"
        ),
        "tied_nomc_inelig_canwork": RegimeSpec(
            his="tied", mc="nomc", ss="inelig", canwork="canwork"
        ),
        "nongroup_nomc_inelig_canwork": RegimeSpec(
            his="nongroup", mc="nomc", ss="inelig", canwork="canwork"
        ),
        "retiree_dimc_inelig_canwork": RegimeSpec(
            his="retiree", mc="dimc", ss="inelig", canwork="canwork"
        ),
        "nongroup_dimc_inelig_canwork": RegimeSpec(
            his="nongroup", mc="dimc", ss="inelig", canwork="canwork"
        ),
        "retiree_nomc_choose_canwork": RegimeSpec(
            his="retiree", mc="nomc", ss="choose", canwork="canwork"
        ),
        "tied_nomc_choose_canwork": RegimeSpec(
            his="tied", mc="nomc", ss="choose", canwork="canwork"
        ),
        "nongroup_nomc_choose_canwork": RegimeSpec(
            his="nongroup", mc="nomc", ss="choose", canwork="canwork"
        ),
        "retiree_dimc_choose_canwork": RegimeSpec(
            his="retiree", mc="dimc", ss="choose", canwork="canwork"
        ),
        "nongroup_dimc_choose_canwork": RegimeSpec(
            his="nongroup", mc="dimc", ss="choose", canwork="canwork"
        ),
        "retiree_oamc_choose_canwork": RegimeSpec(
            his="retiree", mc="oamc", ss="choose", canwork="canwork"
        ),
        "tied_oamc_choose_canwork": RegimeSpec(
            his="tied", mc="oamc", ss="choose", canwork="canwork"
        ),
        "nongroup_oamc_choose_canwork": RegimeSpec(
            his="nongroup", mc="oamc", ss="choose", canwork="canwork"
        ),
        "retiree_oamc_forced_canwork": RegimeSpec(
            his="retiree", mc="oamc", ss="forced", canwork="canwork"
        ),
        "tied_oamc_forced_canwork": RegimeSpec(
            his="tied", mc="oamc", ss="forced", canwork="canwork"
        ),
        "nongroup_oamc_forced_canwork": RegimeSpec(
            his="nongroup", mc="oamc", ss="forced", canwork="canwork"
        ),
        "retiree_oamc_forced_forcedout": RegimeSpec(
            his="retiree", mc="oamc", ss="forced", canwork="forcedout"
        ),
        "nongroup_oamc_forced_forcedout": RegimeSpec(
            his="nongroup", mc="oamc", ss="forced", canwork="forcedout"
        ),
    }
)

config = MODEL_CONFIG


@dataclass(frozen=True)
class Grids:
    assets: IrregSpacedGrid
    aime: PiecewiseLinSpacedGrid
    pension_wealth: LinSpacedGrid
    consumption_dollars: IrregSpacedGrid
    wage_res: RouwenhorstAR1Process
    hcc_persistent: RouwenhorstAR1Process
    hcc_transitory: NormalIIDProcess
    pref_type: DiscreteGrid
    grid_config: GridConfig
    """Grid sizes and numerical settings used to construct each solver."""


# `pension_wealth` is a carried state (`Phased(solve=..., simulate=Grid)`):
# imputed via a derived function in solve (never a solve grid axis) and
# carried per agent in simulate. The grid is simulate-side metadata only —
# it fixes the state's continuous kind and float dtype. Seeds are taken
# verbatim from the initial conditions without bound-clamping, and the state
# is never an interpolation axis, so neither the bounds nor the point count
# affect solve cost or the simulated values.
_PENSION_WEALTH_GRID = LinSpacedGrid(start=0.0, stop=2_000_000.0, n_points=2)


# Asset grid: `_ASSETS_SINH_SCALE * sinh(u)` with `u` evenly spaced on each side
# of zero. The spacing is about `_ASSETS_SINH_SCALE * du` near zero, where the
# consumption floor and the SSI asset tests bite, and geometric (ratio `e^du`) for
# large holdings. The top node is the largest initial asset holding in the data.
_ASSETS_TOP = 12_000_000.0
_ASSETS_SINH_SCALE = 10_000.0
# Share of nodes below zero; the negative branch only has to reach the borrowing
# limit.
_ASSETS_NEGATIVE_SHARE = 5 / 24


# AR(1) persistence of the Rouwenhorst shocks. Calibrated once; not
# routed through fixed_params because they shape the grid topology
# rather than feed any DAG function. The Rouwenhorst innovation std is
# `sqrt(1 - rho**2)` so the grid carries unit unconditional variance.
_HCC_RHO = 0.925
_WAGE_RHO = 0.977


def build_grids(
    *,
    grid_config: GridConfig,
    pia_aime_grid: ArrayLike,
    wage_params: WageParams,
    pref_type_grid: DiscreteGrid,
    consumption_dollars_points: tuple[float, ...] | None = None,
) -> Grids:
    """Build continuous-state/action grids from a `GridConfig`.

    The AIME grid is `PiecewiseLinSpacedGrid` breakpointed at the PIA
    bends in `pia_aime_grid`. The assets grid
    (`build_assets_grid`) runs from `-max_annual_labor_income`, computed
    from `wage_params` (`log_ft_wage_mean`, `log_ft_wage_std`,
    `adj_wage_hours_*`), to the largest initial asset holding.

    `consumption_dollars_points` fixes the consumption action grid at
    construction (the DC-EGM kernel needs it then); `None` keeps the
    runtime-points grid completed per iteration via params injection.
    """
    # Unit-variance standardised shocks: the total_costs / wage
    # formulas rescale these by fixed_params-level std parameters
    # (std_xsect_persistent for hcc, log_ft_wage_std for wage). For the
    # grid to have unconditional variance 1, the Rouwenhorst innovation
    # std must be √(1 − ρ²). Passing the σ_y itself (≈0.577 for hcc,
    # 0.5627 for wage) would mis-scale the grid.
    wage_res = RouwenhorstAR1Process(
        n_points=grid_config.n_wage_res_gridpoints,
        rho=_WAGE_RHO,
        sigma=(1.0 - _WAGE_RHO**2) ** 0.5,
        mu=0.0,
    )
    hcc_persistent = get_hcc_persistent_shock(grid_config=grid_config)
    hcc_transitory = NormalIIDProcess(
        n_points=grid_config.n_hcc_transitory_gridpoints,
        gauss_hermite=True,
        mu=0.0,
        sigma=1.0,
    )

    assets_start = -_compute_max_annual_labor_income(
        wage_params=wage_params, wage_res_grid=wage_res
    )

    return Grids(
        assets=build_assets_grid(
            floor=assets_start, n_points=grid_config.n_assets_gridpoints
        ),
        aime=_build_aime_grid(
            pia_aime_grid=pia_aime_grid,
            points_per_segment=grid_config.aime_points_per_segment,
        ),
        pension_wealth=_PENSION_WEALTH_GRID,
        consumption_dollars=(
            IrregSpacedGrid(n_points=grid_config.n_consumption_dollars_gridpoints)
            if consumption_dollars_points is None
            else IrregSpacedGrid(points=np.asarray(consumption_dollars_points))
        ),
        wage_res=wage_res,
        hcc_persistent=hcc_persistent,
        hcc_transitory=hcc_transitory,
        pref_type=pref_type_grid,
        grid_config=grid_config,
    )


def build_assets_grid(*, floor: float, n_points: int) -> IrregSpacedGrid:
    """Return the sinh-spaced asset grid from `floor` to `_ASSETS_TOP`.

    `round(n_points * _ASSETS_NEGATIVE_SHARE)` nodes (at least one) lie below
    zero, starting at `floor`; the rest run from exactly zero to `_ASSETS_TOP`.
    On each side the nodes are `_ASSETS_SINH_SCALE * sinh(u)` with `u` evenly
    spaced, so the grid is fine near zero and geometric for large holdings.

    Args:
        floor: Borrowing limit, the bottom node. Must be negative.
        n_points: Total number of nodes.

    Returns:
        The asset grid.

    """
    n_negative = max(1, round(n_points * _ASSETS_NEGATIVE_SHARE))
    scale = _ASSETS_SINH_SCALE
    negative = scale * np.sinh(
        np.linspace(np.arcsinh(floor / scale), 0.0, n_negative + 1)[:-1]
    )
    positive = scale * np.sinh(
        np.linspace(0.0, np.arcsinh(_ASSETS_TOP / scale), n_points - n_negative)
    )
    negative[0] = floor
    positive[-1] = _ASSETS_TOP
    return IrregSpacedGrid(points=np.concatenate([negative, positive]))


def get_hcc_persistent_shock(*, grid_config: GridConfig) -> RouwenhorstAR1Process:
    """Return the persistent-HCC AR(1) shock grid for a given `grid_config`.

    Exposed so callers that need the shock's gridpoints / transition
    probs (e.g. `assemble_fixed_params`, the HCC insurer predictor)
    can derive them from `grid_config` alone without instantiating a
    full `Model`.
    """
    return RouwenhorstAR1Process(
        n_points=grid_config.n_hcc_persistent_gridpoints,
        rho=_HCC_RHO,
        sigma=(1.0 - _HCC_RHO**2) ** 0.5,
        mu=0.0,
    )


def get_hcc_persistent_grid_points(*, grid_config: GridConfig) -> FloatND:
    """Materialise the persistent-HCC shock gridpoints for `grid_config`."""
    return get_hcc_persistent_shock(grid_config=grid_config).to_jax()


def _build_aime_grid(
    *, pia_aime_grid: ArrayLike, points_per_segment: tuple[int, int, int, int]
) -> PiecewiseLinSpacedGrid:
    """Return the AIME grid.

    The grid is piecewise-linspaced with breakpoints at the PIA bends
    in `pia_aime_grid` and `points_per_segment` in
    each segment. The fifth bend point is the delayed-retirement-credit
    extension above the taxable max, so the grid carries four segments.
    `n_aime_gridpoints` from `grid_config` is ignored on this path.
    """
    kinks = [float(k) for k in np.asarray(pia_aime_grid)]
    return PiecewiseLinSpacedGrid(
        start=kinks[0],
        stop=kinks[4],
        breakpoints=(
            GridBreakpoint(value=kinks[1]),
            GridBreakpoint(value=kinks[2]),
            GridBreakpoint(value=kinks[3]),
        ),
        points_per_segment=points_per_segment,
    )


def _compute_max_annual_labor_income(
    *,
    wage_params: WageParams,
    wage_res_grid: RouwenhorstAR1Process,
) -> float:
    """Return the annual labor income at the top of the wage grid.

    Used to set the assets-floor so that someone at the floor cannot
    close the gap in a single year even working full-time at the
    wage-grid upper bound — the "tough case" the model should be able
    to represent without extrapolating outside the asset grid.

    Formula matches `labor_market.labor_income` at the max-wage,
    max-hours corner:
        max_wage = exp(max(log_ft_wage_mean) + log_ft_wage_std * max(wage_res))
        income   = max_wage * max_hours**(1 + exp) * int**(-exp)
    """
    log_ft_wage_mean = np.asarray(wage_params["log_ft_wage_mean"])
    log_ft_wage_std = float(np.asarray(wage_params["log_ft_wage_std"]))
    adj_wage_hours_exp = float(np.asarray(wage_params["adj_wage_hours_exp"]))
    adj_wage_hours_int = float(np.asarray(wage_params["adj_wage_hours_int"]))

    max_wage_res = float(wage_res_grid.get_gridpoints().max())
    max_wage = float(
        np.exp(float(log_ft_wage_mean.max()) + log_ft_wage_std * max_wage_res)
    )
    max_hours = float(labor_market.HOURS_VALUES.max())

    return (
        max_wage
        * max_hours ** (1.0 + adj_wage_hours_exp)
        * adj_wage_hours_int ** (-adj_wage_hours_exp)
    )


def age_stages(
    *, final_age: int
) -> tuple[tuple[tuple[int, int], tuple[str, str]], ...]:
    """Return the structural stages living through ages before `final_age`.

    Shared by scheduled support and the numerical router. Each stage covers the
    half-open age interval `[start, stop)`, cut off at `final_age`, the first
    age at which everybody is dead. A stage that starts at or after `final_age`
    covers no age.
    """
    stages = (
        ((config.start_age, config.ss_early_age), ("nomc_inelig", "dimc_inelig")),
        ((config.ss_early_age, config.medicare_age), ("nomc_choose", "dimc_choose")),
        (
            (config.medicare_age, config.ss_forced_age),
            ("forced_choose", "forced_choose"),
        ),
        (
            (config.ss_forced_age, config.work_forced_out_age),
            ("forced_forced", "forced_forced"),
        ),
        ((config.work_forced_out_age, config.end_age), ("forcedout", "forcedout")),
    )
    return tuple(
        ((start, min(stop, final_age)), branches) for (start, stop), branches in stages
    )


# The living regimes an agent may start in: pre-claiming, pre-Medicare.
ENTRY_REGIMES = (
    "retiree_nomc_inelig_canwork",
    "tied_nomc_inelig_canwork",
    "nongroup_nomc_inelig_canwork",
    "retiree_dimc_inelig_canwork",
    "nongroup_dimc_inelig_canwork",
)


def build_entry_initial_nodes(*, ages: tuple[int, ...]) -> InitialNodes:
    """Admit the entry regimes at the baseline estimation-sample ages.

    Shared by every model variant. Later ages, and `dead` at any age, are reached
    only through transitions. Start ages stop before the final age, at which
    everybody is dead.
    """
    return InitialNodes(
        by_age={
            age: ENTRY_REGIMES
            for age in ages[:-1]
            if config.start_age <= age <= config.last_start_age
        }
    )


_STAGE_KEY = frozendict(
    {
        ("nomc", "inelig", "canwork"): "nomc_inelig",
        ("dimc", "inelig", "canwork"): "dimc_inelig",
        ("nomc", "choose", "canwork"): "nomc_choose",
        ("dimc", "choose", "canwork"): "dimc_choose",
        ("oamc", "choose", "canwork"): "forced_choose",
        ("oamc", "forced", "canwork"): "forced_forced",
        ("oamc", "forced", "forcedout"): "forcedout",
    }
)


def transition_ages(
    spec: RegimeSpec, *, ages: tuple[int, ...] = MODEL_AGES
) -> tuple[int, ...]:
    """Exact source coordinates at which the template declares its law.

    Empty when the regime's stage starts at or after the final age of `ages`.
    """
    key = _STAGE_KEY.get((spec.mc, spec.ss, spec.canwork))
    for (start, stop), branches in age_stages(final_age=ages[-1]):
        if key in branches:
            return tuple(age for age in ages if start <= age < stop)
    raise ValueError(f"Unknown regime spec: {spec}")


# Model-level params that only the regimes able to claim Social Security read.
CLAIMING_PARAMS = frozenset(
    {
        "early_ret_adjustment",
        "earnings_test_fraction",
        "earnings_test_threshold",
        "normal_retirement_age",
    }
)


def reachable_regimes(*, ages: tuple[int, ...]) -> tuple[RegimeName, ...]:
    """Return the living regimes a model over `ages` can reach.

    A regime is reachable when its stage covers a source age before the final
    age, the same rule that gives it transition ages and edges.
    """
    return tuple(
        name for name, spec in REGIME_SPECS.items() if transition_ages(spec, ages=ages)
    )


def select_horizon_params[V](
    *, params: frozendict[str, V], ages: tuple[int, ...]
) -> frozendict[str, V]:
    """Return the entries of `params` that a model over `ages` reads.

    `params` is written for the full horizon. The regime-level entries of
    regimes `reachable_regimes` excludes are left out, and so are
    `CLAIMING_PARAMS` when no reachable regime can claim Social Security.
    Every entry is kept for the full horizon.
    """
    reachable = reachable_regimes(ages=ages)
    unreachable = set(REGIME_SPECS) - set(reachable)
    if not any(REGIME_SPECS[name].ss != "inelig" for name in reachable):
        unreachable |= CLAIMING_PARAMS
    return frozendict(
        {key: value for key, value in params.items() if key not in unreachable}
    )


def build_restart_initial_nodes(*, ages: tuple[int, ...] | range) -> InitialNodes:
    """Admit every living regime active at each of `ages` as a start.

    A simulation restarted from the states another simulation reached at some
    age starts in whichever living regime that simulation had arrived at.
    """
    return InitialNodes(
        by_age={
            age: tuple(
                name
                for name, spec in REGIME_SPECS.items()
                if age in transition_ages(spec)
            )
            for age in ages
        }
    )


def next_model_age(period: Period, *, ages: tuple[int, ...]) -> FloatND:
    """Advance by one position on `ages`, never by an assumed number of years.

    Dynamic JAX period lookup and the construction-time schedule use the same
    clock. Only covered nonterminal source periods call this function; no
    clipping or extrapolation of invalid period indices is part of the contract.
    This does not by itself recalibrate ACA to a different period length.
    """
    return jnp.asarray(np.asarray([float(age) for age in ages[1:]]))[period]


def _target_pair(
    next_age: int, group: frozendict[str, int], *, final_age: int
) -> tuple[int, int]:
    if next_age == final_age:
        dead = int(RegimeId.dead)
        return dead, dead
    for (start, stop), branches in age_stages(final_age=final_age):
        if start <= next_age < stop:
            return group[branches[0]], group[branches[1]]
    raise ValueError(f"Next age {next_age} is outside the declared stages")


def build_regime_edges(
    *,
    spec: RegimeSpec,
    target_groups: tuple[frozendict[str, int], ...],
    ages: tuple[int, ...],
) -> frozendict[RegimeName, tuple[int, ...]]:
    """Map each destination to the exact source ages that can reach it."""
    # Both Medicare branches are reachable from every living regime: before 65 a
    # non-worker who becomes disabled moves onto disability Medicare.
    id_to_name = {
        int(getattr(RegimeId, name)): name for name in (*REGIME_SPECS, "dead")
    }
    grouped: dict[RegimeName, list[int]] = {}
    next_age_by_age = dict(itertools.pairwise(ages))
    for age in transition_ages(spec, ages=ages):
        next_age = next_age_by_age[age]
        pairs = tuple(
            _target_pair(next_age, group, final_age=ages[-1]) for group in target_groups
        )
        supported_ids = {target for pair in pairs for target in pair}
        target_ids = tuple(sorted(supported_ids | {int(RegimeId.dead)}))
        for target_id in target_ids:
            grouped.setdefault(id_to_name[target_id], []).append(age)
    return frozendict(
        {target: tuple(source_ages) for target, source_ages in grouped.items()}
    )


def build_model_edges(
    *, ages: tuple[int, ...] = MODEL_AGES
) -> frozendict[RegimeName, frozendict[RegimeName, tuple[int, ...]]]:
    """Declare the policy-invariant topology of the living ACA regimes."""
    return frozendict(
        {
            name: build_regime_edges(
                spec=spec, target_groups=make_targets(name), ages=ages
            )
            for name, spec in REGIME_SPECS.items()
        }
    )


def build_regime_transition(
    *,
    spec: RegimeSpec,
    transition_func: Callable[..., FloatND],
    target_groups: tuple[frozendict[str, int], ...],
    ages: tuple[int, ...],
) -> ByAge:
    """Name each destination's probability cell at the source ages that reach it.

    One scalar probability cell per destination is shared by every source age;
    the ages with the same destinations form one case. A regime whose stage
    starts at or after the final age of `ages` is unreachable; its schedule
    holds only the `dead` cell as a default that no period reads.
    """
    edges = build_regime_edges(spec=spec, target_groups=target_groups, ages=ages)
    cells = build_granular_regime_transition(
        transition_func=transition_func,
        target_ids=tuple(int(getattr(RegimeId, target)) for target in edges),
    )
    ages_by_targets: dict[tuple[RegimeName, ...], list[int]] = {}
    for age in transition_ages(spec, ages=ages):
        targets = tuple(
            target for target, source_ages in edges.items() if age in source_ages
        )
        ages_by_targets.setdefault(targets, []).append(age)
    if not ages_by_targets:
        return ByAge(cases={}, default=cells)
    return ByAge(
        cases={
            tuple(ages): {target: cells[target] for target in targets}
            for targets, ages in ages_by_targets.items()
        }
    )


def build_states(spec: RegimeSpec, grids: Grids) -> frozendict[StateName, StateEntry]:
    """Build the regime-level state dict for a non-dead regime.

    Contains only the spec-dependent states; the states shared by every
    living regime are broadcast from the model level (`build_model_states`).
    """
    can_work = spec.canwork == "canwork"

    states: dict[StateName, StateEntry] = {}
    states["health"] = DiscreteGrid(
        category_class=Health if spec.mc == "oamc" else HealthWithDisability,
    )
    if can_work:
        states["log_ft_wage_res"] = grids.wage_res
    if can_work and spec.his != "tied":
        states["lagged_labor_supply"] = DiscreteGrid(
            category_class=LaggedLaborSupply,
        )
    if spec.ss == "choose":
        states["claimed_ss"] = DiscreteGrid(
            category_class=ClaimedSS,
        )
    return frozendict(states)


def build_actions(
    spec: RegimeSpec, grids: Grids
) -> frozendict[ActionName, ActionEntry]:
    """Build the action dict for a non-dead regime.

    Every choice the regime's structure affords is a live action: whether to
    claim Social Security where claiming is neither impossible nor already
    forced, how many hours to work where work is still available, and whether
    to buy non-group coverage before Medicare. Which solver runs the regime
    does not enter — a solver that cannot carry a choice refuses the regime
    rather than being handed a narrower one.
    """
    actions: dict[ActionName, ActionEntry] = {}
    if spec.ss == "choose":
        actions["claim_ss"] = DiscreteGrid(category_class=ClaimedSS)
    if spec.canwork == "canwork":
        actions["labor_supply"] = DiscreteGrid(category_class=LaborSupply)
    if spec.his == "nongroup" and spec.mc == "nomc":
        actions["buy_private"] = DiscreteGrid(category_class=BuyPrivate)
    actions["consumption_dollars"] = grids.consumption_dollars
    return frozendict(actions)


def build_regime_probs(target: IntND, survival: FloatND) -> FloatND:
    """Build regime transition probability vector."""
    probs = jnp.zeros(19)
    probs = probs.at[RegimeId.dead].set(1.0 - survival)
    return probs.at[target].add(survival)


def build_regime_probs_with_di_medicare(
    *,
    target_dimc: IntND,
    target_nomc: IntND,
    prob_dimc: FloatND,
    survival: FloatND,
) -> FloatND:
    """Build the regime probability vector with the disability-Medicare split.

    Survivors land in `target_dimc` with probability `prob_dimc` and in
    `target_nomc` otherwise. From age 65 on both targets are the same `oamc`
    regime, so the split is immaterial there.
    """
    probs = jnp.zeros(19)
    probs = probs.at[RegimeId.dead].set(1.0 - survival)
    probs = probs.at[target_dimc].add(survival * prob_dimc)
    return probs.at[target_nomc].add(survival * (1.0 - prob_dimc))


def prob_di_medicare_next(
    labor_supply: IntND,
    prob_disabled: FloatND,
) -> FloatND:
    """Probability of holding disability Medicare next period.

    Before 65, Medicare covers households that are disabled and did not work
    in the previous period: the household must not work this period and be
    disabled next period, which happens with probability `prob_disabled`
    (`prob_disabled_next[period, health]`, 0 from 65 on, where the split does
    not matter; see `build_regime_probs_with_di_medicare`).

    Callers index `prob_disabled_next` in their own body: pylcm reads the
    indexing expression from the consuming function's source to lay out the
    `(age, health)` Series.
    """
    return jnp.where(labor_supply == LaborSupply.do_not_work, prob_disabled, 0.0)


def build_granular_regime_transition(
    *,
    transition_func: Callable[..., FloatND],
    target_ids: tuple[int, ...],
) -> frozendict[RegimeName, StochasticTransition]:
    """Build the regime's per-target probability cells.

    Each cell evaluates the regime's probability vector and selects its
    target's entry. `build_regime_transition` schedules the cells by source age.
    """
    id_to_name = {
        int(getattr(RegimeId, name)): name for name in (*REGIME_SPECS, "dead")
    }
    declared = sorted({*(int(i) for i in target_ids), int(RegimeId.dead)})
    return frozendict(
        {
            id_to_name[target_id]: StochasticTransition(
                func=_prob_of_target(
                    transition_func=transition_func, target_id=target_id
                )
            )
            for target_id in declared
        }
    )


def _prob_of_target[**P](
    *, transition_func: Callable[P, FloatND], target_id: int
) -> Callable[P, FloatND]:
    """Select one target's probability from the regime's probability vector."""

    @functools.wraps(transition_func)
    def cell(*args: P.args, **kwargs: P.kwargs) -> FloatND:
        return transition_func(*args, **kwargs)[target_id]

    return cell


# Broadcast functions the bequest DAG reads: the pref-type-indexed scalars
# resolve their per-cell value from the broadcast `pref_type` state.
_DEAD_KEEPS = frozenset(
    {
        "consumption_weight",
        "coefficient_rra",
        "discount_factor",
        "utility_scale_factor",
    }
)


def build_dead_regime(*, solver: SolverName = "brute_force") -> Regime:
    """Build the terminal dead regime.

    `dead` owns two functions, the bequest `utility` and the per-type bequest
    weight `scaled_bequest_weight`; everything else arrives via the
    model-level broadcast:

    - states: `assets` and `pref_type` survive DAG pruning (the bequest
      utility reads them); the remaining broadcast states are pruned.
    - functions: the pref-type-indexed scalars in `_DEAD_KEEPS` stay; every
      other broadcast function is masked with `None` so its unresolvable
      inputs (e.g. `pension_benefit`) don't surface as params in the dead
      template.
    - constraints: every broadcast constraint is masked because `dead` has no
      consumption action.
    - `pension_wealth` is masked explicitly: a carried state is rejected in
      terminal regimes before pruning could drop it.
    """
    function_masks = {
        name: None
        for name in build_model_functions(solver=solver)
        if name not in _DEAD_KEEPS
    }
    constraint_masks = dict.fromkeys(build_model_constraints(solver=solver))
    return Regime(
        functions={
            "utility": preferences.bequest,
            "scaled_bequest_weight": preferences.scaled_bequest_weight,
            **function_masks,
        },
        constraints=constraint_masks,
        states={"pension_wealth": None},
    )


def select_ss_benefit(spec: RegimeSpec) -> Callable[..., FloatND]:
    """Select the appropriate SS benefit function for a regime."""
    ss = spec.ss

    if ss == "forced":
        return social_security.benefit_forced
    if ss == "choose" and spec.mc == "oamc":
        return social_security.benefit_choose_post65
    if ss == "choose":
        return social_security.benefit_choose_pre65
    return social_security.benefit_inelig_pre65


def _select_leisure(spec: RegimeSpec) -> Callable[..., FloatND]:
    """Select the leisure function for a non-dead regime."""
    if spec.canwork == "forcedout":
        return preferences.leisure_forcedout
    if spec.his == "tied":
        return preferences.leisure_canwork_tied
    return preferences.leisure_canwork_retiree_or_nongroup


def build_model_functions(
    *, solver: SolverName = "brute_force"
) -> frozendict[FunctionName, FunctionEntry]:
    """Build the model-level functions broadcast into every regime.

    Contains exactly the functions that are identical across all 18 living
    regimes AND are never swapped by the ACA policy overlay. Spec-dependent
    selections (`good_health`, `leisure`, `oop_costs`, …) and overlay-swapped
    names (`is_medicaid_eligible`, `cash_on_hand`, `primary_oop`,
    `after_tax_income`) stay regime-level in `build_common_functions`: pylcm
    refuses a name defined at both levels, so a regime can only swap a
    regime-level entry. The `dead` regime masks every entry the
    bequest DAG does not read (see `build_dead_regime`). Under DC-EGM the
    solver-contract functions join the broadcast set.
    """
    functions: dict[FunctionName, FunctionEntry] = {}
    if solver == "dcegm":
        # DC-EGM solves every living regime, so the solver-contract functions are
        # broadcast model-wide. NBEGM solves only the M1 regime, which carries
        # them at regime level (see `_nongroup.build_regime`); broadcasting them
        # would force every brute regime to supply the solver's
        # `marginal_continuation`.
        functions |= build_dcegm_functions()
    functions["total_health_costs"] = health_insurance.total_costs
    functions["capital_income"] = assets_and_income.capital_income
    functions["spousal_income_amount"] = labor_market.spousal_income_amount
    functions["is_married"] = labor_market.is_married
    functions["equivalence_scale"] = preferences.equivalence_scale
    functions["utility_scale_factor"] = preferences.utility_scale_factor
    functions["consumption_weight"] = preferences.consumption_weight
    functions["coefficient_rra"] = preferences.coefficient_rra
    functions["discount_factor"] = preferences.discount_factor

    # PIA from pre-computed lookup table
    functions["pia"] = social_security.pia

    # SSI/Medicaid (eligibility itself is overlay-swapped, hence regime-level)
    functions["countable_income"] = health_insurance.countable_income
    functions["is_ssi_eligible"] = health_insurance.is_ssi_eligible
    functions["ssi_benefit"] = health_insurance.ssi_benefit

    # Taxes
    functions["taxable_ss_benefit"] = taxes.taxable_ss_benefit
    functions["gross_income"] = taxes.gross_income
    # Every living regime carries pension wealth and the solve-phase pension
    # assets adjustment, both of which scale by the marginal income tax rate.
    functions["marginal_tax_rate"] = taxes.marginal_rate

    # Transfers
    functions["consumption_dollars_floor"] = assets_and_income.consumption_dollars_floor
    if solver == "brute_force":
        functions["transfers"] = assets_and_income.transfers
    functions["consumption_equiv"] = preferences.consumption_equiv

    return frozendict(functions)


def build_dcegm_functions() -> frozendict[FunctionName, FunctionEntry]:
    """Build the regime functions the DC-EGM contract requires.

    Invariant across all living regimes, so they join the model-level
    broadcast; `dead` masks them like the other broadcast functions.
    """
    return frozendict(
        {
            "resources": assets_and_income.resources,
            "savings": assets_and_income.savings,
            "inverse_marginal_utility": preferences.inverse_marginal_utility,
        }
    )


def build_nbegm_functions() -> frozendict[FunctionName, FunctionEntry]:
    """Build the regime functions the NBEGM solver-contract requires.

    NBEGM inverts the Euler equation internally (CRRA from the utility
    parameters), so unlike DC-EGM it needs only the savings-form budget
    (`resources`) and the post-decision savings node — not
    `inverse_marginal_utility`.
    """
    return frozendict(
        {
            "resources": assets_and_income.resources,
            "savings": assets_and_income.savings,
        }
    )


def build_model_constraints(
    *, solver: SolverName
) -> frozendict[FunctionName, ConstraintEntry]:
    """Build the model-level constraints broadcast into every regime.

    `dead` masks every constraint because it has no consumption action.

    Grid search evaluates the action-level predicates directly: the borrowing
    constraint and the household's own consumption floor. An EGM-family
    solve proves the equivalent post-decision lower bound from its savings
    grid, while forward simulation receives the solver's intrinsic budget
    mask over the consumption grid; it does not carry the own-floor bound.
    """
    borrowing_constraint = (
        assets_and_income.borrowing_constraint
        if solver == "brute_force"
        else post_decision_lower_bound(margin=ACA_LIQUID_MARGIN, lower=0.0)
    )
    constraints: dict[FunctionName, ConstraintEntry] = {
        "borrowing_constraint": borrowing_constraint,
    }
    if solver == "brute_force":
        constraints["consumption_floor_constraint"] = (
            assets_and_income.consumption_above_floor
        )
    return frozendict(constraints)


def build_model_states(grids: Grids) -> frozendict[StateName, StateEntry]:
    """Build the model-level states broadcast into every regime.

    These are the states every living regime carries with an identical grid.
    pylcm prunes them per regime by DAG reachability, so `dead` keeps only
    `assets` and `pref_type` (the bequest DAG). Placement is configured
    separately through the model execution policy.
    """
    return frozendict(
        {
            "assets": grids.assets,
            "aime": grids.aime,
            "pension_wealth": Phased(
                solve=pensions.wealth,
                simulate=grids.pension_wealth,
            ),
            "lagged_hcc_persistent": grids.hcc_persistent,
            "lagged_hcc_transitory": grids.hcc_transitory,
            "spousal_income": DiscreteGrid(
                category_class=SpousalIncome,
            ),
            "pref_type": grids.pref_type,
        }
    )


def build_model_state_transitions() -> frozendict[StateName, StateTransitionEntry]:
    """Build the model-level laws of motion for the broadcast states.

    Only the laws that are identical across all living regimes live here;
    `assets` and `aime` evolve spec-dependently and keep their laws in
    `build_state_transitions`. The hcc shocks are stochastic processes with
    intrinsic transitions.
    """
    return frozendict(
        {
            "pref_type": fixed_transition("pref_type"),
            "spousal_income": StochasticTransition(
                func=labor_market.next_spousal_income
            ),
            # Carried state: evolved only in simulate (in solve, `pension_wealth`
            # is re-imputed from AIME each period and has no transition).
            "pension_wealth": pensions.wealth_next_before_adjustment,
        }
    )


def build_common_functions(
    spec: RegimeSpec, *, subtract_bill: bool = False
) -> frozendict[FunctionName, FunctionEntry]:
    """Build the regime-level functions dict for a non-dead regime.

    Contains the spec-dependent selections and the overlay-swapped names;
    everything identical across living regimes is broadcast from the model
    level (`build_model_functions`). Per-HIS modules add utility, ss_benefit,
    his, gets_medicare, hic_premium, and pension entries.
    """
    can_work = spec.canwork == "canwork"

    functions: dict[FunctionName, FunctionEntry] = {}
    functions["good_health"] = (
        health.is_good_health_2 if spec.mc == "oamc" else health.is_good_health_3
    )
    has_buy_private = spec.his == "nongroup" and spec.mc == "nomc"
    functions["primary_oop"] = (
        health_insurance.primary_oop
        if has_buy_private
        else health_insurance.insured_oop
    )
    # Medicaid pays on top of the primary cover, except in the non-group
    # regimes before Medicare, where it replaces private or no cover.
    functions["oop_costs"] = (
        health_insurance.oop_with_medicaid_replacing_private
        if has_buy_private
        else health_insurance.oop_with_medicaid
    )

    if can_work:
        functions["working_hours_value"] = labor_market.working_hours_value
        functions["wage"] = labor_market.wage
        functions["labor_income"] = labor_market.income
        functions["fixed_cost_of_work"] = preferences.fixed_cost_of_work

    functions["leisure"] = _select_leisure(spec)
    functions["utility"] = preferences.u_alive

    if spec.mc != "oamc":  # pre-65: SSDI needs dropout-adjusted PIA
        functions["ssdi_pia"] = social_security.ssdi_pia

    # SSI categorical track: `crossed_oamc_threshold` is a per-regime constant
    # fixed param;
    # `is_disabled` reads the disability health state where the regime carries
    # it (pre-65 `nomc`/`dimc`) and is constant False post-65 (`oamc`).
    functions["is_disabled"] = (
        health_insurance.is_disabled_never
        if spec.mc == "oamc"
        else health_insurance.is_disabled_from_health
    )
    # Swapped per policy variant by the ACA overlay, hence regime-level
    functions["predicted_hcc_insurer"] = health_insurance.hcc_insurer_predicted
    functions["is_medicaid_eligible"] = health_insurance.is_medicaid_eligible
    functions["after_tax_income"] = taxes.after_tax_income
    if subtract_bill:
        functions["assets_before_bill"] = assets_and_income.assets_before_bill
        functions["negative_oop_costs"] = health_insurance.negative_oop_costs
        functions["assets_before_bill_when_dead"] = (
            assets_and_income.assets_before_bill_when_dead
        )
    functions["premium_default"] = assets_and_income.premium_default
    functions["cash_on_hand"] = assets_and_income.cash_on_hand

    # Earnings test credit-back (only choose+canwork: has claim_ss + claimed_ss)
    if spec.ss == "choose" and can_work:
        functions["benefit_withheld_fraction"] = (
            social_security.benefit_withheld_fraction
        )

    return frozendict(functions)


def _zero_pension_accrual() -> FloatND:
    """Pension accrual for regimes without labor earnings (French & Jones 2011).

    Forced-out regimes have no labor supply, so no earnings accrue to pension
    wealth; only the annuity decumulation in
    `pensions.wealth_next_before_adjustment` moves it.
    """
    return jnp.asarray(0.0)


def _zero_pension_assets_adjustment() -> FloatND:
    """Pension assets adjustment during simulate: identically zero.

    Solve corrects next-period assets for the gap between the AIME-imputed
    pension wealth and its accrual-evolved value. Simulate carries the true
    pension wealth as a state, so there is no imputation gap to reconcile.
    """
    return jnp.asarray(0.0)


def build_pension_functions(
    spec: RegimeSpec,
) -> frozendict[FunctionName, FunctionEntry]:
    """Build the pension DAG functions shared by every living regime.

    `pension_wealth` itself is a carried state declared in `build_states`
    (its law of motion lives in `build_state_transitions`): imputed from AIME
    in solve, carried as the agent's true wealth in simulate. These functions
    complete the French & Jones (2011) pension block around it:

    - `full_benefit` (eq. D.2) and the carried state's solve variant
      `pensions.wealth` (eq. D.3) impute pension wealth from PIA.
    - `pension_benefit` (eq. D.4) draws the received benefit from whichever
      pension wealth the phase supplies — imputed in solve, true in simulate.
    - `pension_accrual` is the labour-earnings accrual where the agent can
      work and zero otherwise.
    - `pension_wealth_next_before_adjustment`, `target_his`, and
      `imputed_pension_wealth_next_period` feed the solve-phase
      `pension_assets_adjustment`, which reconciles the accrual-evolved
      pension with next period's AIME imputation; in simulate the adjustment
      is zero because the true wealth is carried directly.
    - in `ss=choose` regimes, `carried_pia` is the PIA the next-period AIME
      encodes: in solve the claim-adjusted PIA corrected so that SS plus
      imputed pension benefits keep their adjusted total
      (`pensions.total_to_pia`); in simulate the claim-adjusted PIA itself.
    """
    can_work = spec.canwork == "canwork"

    functions: dict[FunctionName, FunctionEntry] = {}
    functions["full_benefit"] = pensions.full_benefit
    functions["pension_benefit"] = pensions.benefit
    functions["pension_accrual"] = (
        pensions.accrual if can_work else _zero_pension_accrual
    )
    functions["pension_wealth_next_before_adjustment"] = (
        pensions.wealth_next_before_adjustment
    )
    functions["target_his"] = (
        health_insurance.target_his
        if can_work
        else health_insurance.target_his_forcedout
    )
    functions["pia_unadjusted_next_period"] = (
        social_security.pia_unadjusted_next_period_forced
        if spec.ss == "forced"
        else social_security.pia_unadjusted_next_period
    )
    functions["full_benefit_next_period"] = pensions.full_benefit_next_period
    functions["imputed_pension_wealth_next_period"] = (
        pensions.imputed_pension_wealth_next_period
    )
    if spec.ss == "choose":
        functions["pia_adjusted_next_period"] = social_security.pia_adjusted_next_period
        functions["carried_pia"] = Phased(
            solve=pensions.total_to_pia,
            simulate=social_security.carried_pia_simulate,
        )
    functions["pension_assets_adjustment"] = Phased(
        solve=pensions.assets_adjustment,
        simulate=_zero_pension_assets_adjustment,
    )
    return frozendict(functions)


def precompute_target_regimes(spec: RegimeSpec) -> frozendict[str, int]:
    """Pre-compute target regime IDs for each next-age bracket.

    Coerces each `RegimeId.<name>` (`ScalarInt`, post-pylcm#349) to a
    Python `int` so the returned mapping's values can serve as dict
    keys and `in`-set members downstream.
    """

    def _resolve(his_val: str, mc_val: str, ss_val: str, canwork_val: str) -> int:
        for name, s in REGIME_SPECS.items():
            if (
                s.his == his_val
                and s.mc == mc_val
                and s.ss == ss_val
                and s.canwork == canwork_val
            ):
                return int(getattr(RegimeId, name))
        return int(RegimeId.dead)

    ng_his = "nongroup" if spec.his == "tied" else spec.his

    return frozendict(
        {
            "forcedout": _resolve(ng_his, "oamc", "forced", "forcedout"),
            "forcedout_ng": _resolve("nongroup", "oamc", "forced", "forcedout"),
            "forced_forced": _resolve(spec.his, "oamc", "forced", "canwork"),
            "forced_forced_ng": _resolve("nongroup", "oamc", "forced", "canwork"),
            "forced_choose": _resolve(spec.his, "oamc", "choose", "canwork"),
            "forced_choose_ng": _resolve("nongroup", "oamc", "choose", "canwork"),
            "dimc_choose": _resolve(spec.his, "dimc", "choose", "canwork"),
            "dimc_choose_ng": _resolve("nongroup", "dimc", "choose", "canwork"),
            "nomc_choose": _resolve(spec.his, "nomc", "choose", "canwork"),
            "nomc_choose_ng": _resolve("nongroup", "nomc", "choose", "canwork"),
            "dimc_inelig": _resolve(spec.his, "dimc", "inelig", "canwork"),
            "dimc_inelig_ng": _resolve("nongroup", "dimc", "inelig", "canwork"),
            "nomc_inelig": _resolve(spec.his, "nomc", "inelig", "canwork"),
            "nomc_inelig_ng": _resolve("nongroup", "nomc", "inelig", "canwork"),
        }
    )


_TARGET_KEYS = (
    "forcedout",
    "forced_forced",
    "forced_choose",
    "dimc_choose",
    "nomc_choose",
    "dimc_inelig",
    "nomc_inelig",
)


def make_targets(name: str) -> tuple[frozendict[str, int], frozendict[str, int]]:
    """Build own and nongroup target subsets for a regime name."""
    target_regimes = precompute_target_regimes(REGIME_SPECS[name])
    own = frozendict({k: target_regimes[k] for k in _TARGET_KEYS})
    ng = frozendict({k: target_regimes[k + "_ng"] for k in _TARGET_KEYS})
    return own, ng


def select_target_for_age(
    next_age: int | IntND | FloatND,
    mc_next: bool | BoolND,
    tgts: frozendict[str, int],
    *,
    final_age: int = config.end_age,
) -> IntND:
    """Select with the same stage table that supplies the schedule's support.

    A `next_age` at or after `final_age` selects `dead`.
    """
    result = jnp.asarray(RegimeId.dead)
    for (start, stop), branches in reversed(age_stages(final_age=final_age)):
        target = jnp.where(jnp.array(mc_next), tgts[branches[1]], tgts[branches[0]])
        inside = (next_age >= start) & (next_age < stop)
        result = jnp.where(inside, target, result)
    return result


def build_state_transitions(
    spec: RegimeSpec, *, solver: SolverName = "brute_force", subtract_bill: bool = False
) -> frozendict[StateName, StateTransitionEntry]:
    """Build the regime-level state transitions dict for a non-dead regime.

    Contains only the spec-dependent laws; uniform laws for the broadcast
    states live at the model level (`build_model_state_transitions`).
    `assets` and `aime` are broadcast states whose laws differ per spec,
    so the laws stay here. Under DC-EGM the assets laws take their
    post-decision (savings) form.
    """
    transitions: dict[StateName, StateTransitionEntry] = {}
    transitions["assets"] = _build_per_target_regime_assets(
        spec, solver=solver, subtract_bill=subtract_bill
    )
    transitions["health"] = _build_per_target_regime_health(spec)
    claimed_ss_transition = _build_per_target_regime_claimed_ss(spec)
    if claimed_ss_transition:
        transitions["claimed_ss"] = claimed_ss_transition
    lagged_labor_supply_transition = _build_per_target_regime_lagged_labor_supply(spec)
    if lagged_labor_supply_transition:
        transitions["lagged_labor_supply"] = lagged_labor_supply_transition
    transitions["aime"] = _select_aime_law(spec)
    return frozendict(transitions)


def _select_aime_law(spec: RegimeSpec) -> Callable[..., FloatND]:
    """Select the AIME law of motion for a non-dead regime.

    The claim-age actuarial bake applies only where the agent chooses when to
    claim (`ss=choose`), so only those regimes carry the `claim_ss`/`claimed_ss`
    inputs. `ss=inelig` (cannot claim) uses plain accrual with no claim inputs;
    in `ss=forced` (claims by rule) AIME stays as carried in, with any early
    reduction or delayed credit from the choose regime.

    - post-65 (`oamc`), `choose` → `next_aime` (claim-adjusted)
    - post-65 (`oamc`), `forced` → `next_aime_forced` (AIME frozen)
    - pre-65 (`nomc`/`dimc`), `choose` → `next_aime_disabled` (claim-adjusted)
    - pre-65 (`nomc`/`dimc`), `inelig` → `next_aime_disabled_plain`
    """
    is_choose = spec.ss == "choose"
    if spec.mc == "oamc":
        return (
            social_security.next_aime if is_choose else social_security.next_aime_forced
        )
    return (
        social_security.next_aime_disabled
        if is_choose
        else social_security.next_aime_disabled_plain
    )


# Every input of the out-of-pocket bill that varies across a source's states and
# actions, with its support. The bill reads nothing else besides next period's
# medical-cost draws, the period and parameters.
_BILL_CONDITIONERS: frozendict[str, tuple[int | bool, ...]] = frozendict(
    {
        "is_married": (0, 1),
        "good_health": (0, 1),
        "is_medicaid_eligible": (False, True),
        "buy_private": (int(BuyPrivate.no), int(BuyPrivate.yes)),
        # Under the ACA policy: the four FPL kinks of the cost-sharing schedule
        # give brackets 0-4, and 5 is the neutral bracket.
        "cost_sharing_bracket": tuple(range(6)),
    }
)


def _build_per_target_regime_assets(
    spec: RegimeSpec, *, solver: SolverName = "brute_force", subtract_bill: bool = False
) -> frozendict[RegimeName, Callable[..., FloatND]]:
    """Build per-target assets transitions.

    The `dead` target uses `next_assets_when_dead` (no
    `pension_assets_adjustment`), so the dead per-target DAG does not
    pull in the `next_aime`-dependent imputation chain — `dead` has no
    `aime` state and pylcm cannot resolve `next_aime` there. Non-dead
    targets use the full `next_assets` with the pension correction.
    Under DC-EGM both laws take their post-decision (savings) form. With
    `subtract_bill`, each law is declared as its resources before the bill
    (`assets_before_bill`, `assets_before_bill_when_dead`) plus the shock
    `negative_oop_costs`, conditioned on every source-side input of the bill.
    """
    if subtract_bill and solver != "brute_force":
        msg = f"subtract_hcc_bill needs the brute-force asset law, not {solver!r}."
        raise ValueError(msg)
    living_law: Callable[..., FloatND]
    dead_law: Callable[..., FloatND]
    if solver in ("dcegm", "nbegm"):
        living_law = assets_and_income.next_assets_from_savings
        dead_law = assets_and_income.next_assets_when_dead_from_savings
    elif subtract_bill:
        living_law = AdditiveShockTransition(
            base="assets_before_bill",
            shock="negative_oop_costs",
            conditioners=_BILL_CONDITIONERS,
        )
        dead_law = AdditiveShockTransition(
            base="assets_before_bill_when_dead",
            shock="negative_oop_costs",
            conditioners=_BILL_CONDITIONERS,
        )
    else:
        living_law = assets_and_income.next_assets
        dead_law = assets_and_income.next_assets_when_dead

    target_regimes = precompute_target_regimes(spec)
    id_to_name = {int(getattr(RegimeId, name)): name for name in REGIME_SPECS}

    result: dict[RegimeName, Callable[..., FloatND]] = {}
    seen_ids: set[int] = set()

    for target_id in target_regimes.values():
        if target_id in seen_ids:
            continue
        seen_ids.add(target_id)
        target_name = id_to_name.get(target_id)
        if target_name is None:
            continue
        result[target_name] = living_law

    result["dead"] = dead_law
    return frozendict(result)


def _build_per_target_regime_health(
    spec: RegimeSpec,
) -> frozendict[RegimeName, StochasticTransition]:
    """Build per-target health transitions.

    Pre-65 regimes use HealthWithDisability (3-state), post-65 use Health (2-state).
    Cross-grid transitions (3->2) happen at the age-65 boundary. Between pre-65
    regimes the Medicare outcome reveals next-period disability for
    non-workers, so each target carries the health law conditional on it:

    - `dimc` target: disabled (`next_health_into_dimc`);
    - `nomc` target: not disabled if not working (`next_health_into_nomc`).
    """
    target_regimes = precompute_target_regimes(spec)
    id_to_name = {int(getattr(RegimeId, name)): name for name in REGIME_SPECS}

    result: dict[RegimeName, StochasticTransition] = {}
    seen_ids: set[int] = set()

    for target_id in target_regimes.values():
        if target_id == RegimeId.dead or target_id in seen_ids:
            continue
        seen_ids.add(target_id)
        target_name = id_to_name.get(target_id)
        if target_name is None:
            continue
        target_mc = REGIME_SPECS[target_name].mc
        if spec.mc == "oamc":
            result[target_name] = StochasticTransition(func=health.next_health)
        elif target_mc == "oamc":
            result[target_name] = StochasticTransition(func=health.next_health_cross)
        elif target_mc == "dimc":
            result[target_name] = StochasticTransition(
                func=health.next_health_into_dimc
            )
        else:
            result[target_name] = StochasticTransition(
                func=health.next_health_into_nomc
            )

    return frozendict(result)


def _build_per_target_regime_claimed_ss(
    spec: RegimeSpec,
) -> frozendict[RegimeName, Callable[..., BoolND]]:
    """Build per-target claimed_ss transitions.

    - `choose` regimes (source has `claimed_ss`): absorbing transition.
    - `inelig` regimes (source lacks `claimed_ss`): enter with `ClaimedSS.no`.
    - `forced`/`forcedout` regimes: no targets have `claimed_ss` → empty.
    """
    if spec.ss in ("forced", "forcedout"):
        return frozendict()

    target_regimes = precompute_target_regimes(spec)
    id_to_name = {int(getattr(RegimeId, name)): name for name in REGIME_SPECS}

    result: dict[RegimeName, Callable[..., BoolND]] = {}
    seen_ids: set[int] = set()

    for target_id in target_regimes.values():
        if target_id == RegimeId.dead or target_id in seen_ids:
            continue
        seen_ids.add(target_id)
        target_name = id_to_name.get(target_id)
        if target_name is None:
            continue
        target_spec = REGIME_SPECS[target_name]
        if target_spec.ss != "choose":
            continue

        if spec.ss == "choose":
            result[target_name] = social_security.next_claimed_ss
        elif spec.ss == "inelig":
            result[target_name] = social_security.enter_claimed_ss

    return frozendict(result)


def _build_per_target_regime_lagged_labor_supply(
    spec: RegimeSpec,
) -> frozendict[RegimeName, Callable[..., BoolND]]:
    """Build per-target lagged_labor_supply transitions.

    `lagged_labor_supply` exists in canwork non-tied regimes. Tied regimes
    don't have it as a state but can transition to nongroup regimes that do.
    The transition function is the same (`next_lagged_supply`) since tied
    regimes have `labor_supply` as an action.

    Forcedout regimes have no `labor_supply` and their targets don't have
    `lagged_labor_supply`.
    """
    if spec.canwork != "canwork":
        return frozendict()

    target_regimes = precompute_target_regimes(spec)
    id_to_name = {int(getattr(RegimeId, name)): name for name in REGIME_SPECS}

    result: dict[RegimeName, Callable[..., BoolND]] = {}
    seen_ids: set[int] = set()

    for target_id in target_regimes.values():
        if target_id == RegimeId.dead or target_id in seen_ids:
            continue
        seen_ids.add(target_id)
        target_name = id_to_name.get(target_id)
        if target_name is None:
            continue
        target_spec = REGIME_SPECS[target_name]
        target_has_lagged = (
            target_spec.canwork == "canwork" and target_spec.his != "tied"
        )
        if target_has_lagged:
            result[target_name] = labor_market.next_lagged_supply

    return frozendict(result)
