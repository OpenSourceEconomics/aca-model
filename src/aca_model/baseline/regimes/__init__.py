"""Baseline regime construction package.

Builds the 18-regime model decomposition programmatically from four
structural dimensions: HIS x Medicare x SS x Work.

Pre-65 regimes (mc=nomc/dimc) use HealthWithDisability (3-state).
Post-65 regimes (mc=oamc) use Health (2-state).

Each HIS type (retiree, tied, nongroup) has its own transition logic in a
dedicated submodule. Shared definitions and builders live in _common.
"""

from jax.typing import ArrayLike
from lcm import DiscreteGrid, Regime, Transition
from lcm.solvers import DCEGM, NBEGM
from lcm.typing import RegimeName

from aca_model.baseline.regimes import _nongroup as nongroup
from aca_model.baseline.regimes import _retiree as retiree
from aca_model.baseline.regimes import _tied as tied
from aca_model.baseline.regimes._common import (
    ENTRY_REGIMES,
    REGIME_SPECS,
    Grids,
    RegimeId,
    SolverName,
    build_dead_regime,
    build_entry_initial_nodes,
    build_grids,
    build_model_constraints,
    build_model_functions,
    build_model_state_transitions,
    build_model_states,
    build_restart_initial_nodes,
    reachable_regimes,
    select_horizon_params,
)
from aca_model.baseline.regimes._dcegm import build_dcegm_solver
from aca_model.baseline.regimes._nbegm import build_nbegm_solver
from aca_model.config import GridConfig
from aca_model.typing import ModelSpec, WageParams

__all__ = [
    "ENTRY_REGIMES",
    "REGIME_SPECS",
    "RegimeId",
    "build_all_regimes",
    "build_entry_initial_nodes",
    "build_model_slots",
    "build_regime",
    "build_restart_initial_nodes",
    "nongroup",
    "reachable_regimes",
    "retiree",
    "select_horizon_params",
    "tied",
]

_HIS_BUILDERS = frozendict(
    {
        "retiree": retiree.build_regime,
        "tied": tied.build_regime,
        "nongroup": nongroup.build_regime,
    }
)

_HIS_LAWS = frozendict(
    {
        "retiree": retiree.build_law,
        "tied": tied.build_law,
        "nongroup": nongroup.build_law,
    }
)


def build_regime(
    name: str,
    grids: Grids,
    *,
    dcegm_solver: DCEGM | None = None,
    nbegm_solver: NBEGM | None = None,
) -> Regime:
    """Build a single baseline Regime object for the given regime name."""
    if name == "dead":
        return build_dead_regime(
            solver="brute_force" if dcegm_solver is None else "dcegm"
        )

    spec = REGIME_SPECS[name]
    builder = _HIS_BUILDERS.get(spec.his)
    if builder is None:
        msg = f"Unknown HIS type: {spec.his}"
        raise ValueError(msg)
    return builder(name, grids, dcegm_solver=dcegm_solver, nbegm_solver=nbegm_solver)


def build_all_regimes(
    *,
    grid_config: GridConfig,
    pia_aime_grid: ArrayLike,
    wage_params: WageParams,
    pref_type_grid: DiscreteGrid,
    solver: SolverName = "brute_force",
    consumption_dollars_points: tuple[float, ...] | None = None,
) -> frozendict[RegimeName, Regime]:
    """Build all 19 baseline regimes (18 non-terminal + dead).

    `pia_aime_grid` holds the PIA bends for the AIME piecewise grid;
    `wage_params` sizes the assets-floor to `-max_annual_labor_income`;
    `pref_type_grid` selects the pref-type cardinality (production
    `DiscreteGrid(category_class=PrefType)` or the benchmark's 2-type variant);
    `solver` selects brute force or DC-EGM for every living regime
    (`dead` is terminal and keeps the default);
    `consumption_dollars_points` fixes the consumption action grid at
    construction (required under DC-EGM).
    """
    grids = build_grids(
        grid_config=grid_config,
        pia_aime_grid=pia_aime_grid,
        wage_params=wage_params,
        pref_type_grid=pref_type_grid,
        consumption_dollars_points=consumption_dollars_points,
    )
    dcegm_solver = build_dcegm_solver(grids) if solver == "dcegm" else None
    nbegm_solver = build_nbegm_solver(grids) if solver == "nbegm" else None
    regimes = {}
    for name in REGIME_SPECS:
        regimes[name] = build_regime(
            name,
            grids,
            dcegm_solver=dcegm_solver,
            nbegm_solver=nbegm_solver,
        )
    regimes["dead"] = build_dead_regime(solver=solver)
    return frozendict(regimes)


def build_model_slots(
    *,
    grid_config: GridConfig,
    pia_aime_grid: ArrayLike,
    wage_params: WageParams,
    pref_type_grid: DiscreteGrid,
    ages: tuple[int, ...],
    solver: SolverName = "brute_force",
) -> ModelSpec:
    """Build the shared model topology and broadcast regime slots.

    Returns keyword arguments for `lcm.Model(...)`: the edges, functions,
    constraint, states, and laws of motion shared by all living regimes.
    The ACA overlay swaps only regime-level functions, so the broadcast slots
    are policy-invariant. Under DC-EGM the solver-contract functions join the
    broadcast set; the borrowing constraint is declared under every solver.
    `ages` is the model's age grid, which the edges' age schedules cover.
    """
    grids = build_grids(
        grid_config=grid_config,
        pia_aime_grid=pia_aime_grid,
        wage_params=wage_params,
        pref_type_grid=pref_type_grid,
    )
    return frozendict(
        {
            "edges": build_edges(ages=ages),
            "functions": build_model_functions(solver=solver),
            "constraints": build_model_constraints(solver=solver),
            "states": build_model_states(grids),
            "state_transitions": build_model_state_transitions(),
        }
    )


def build_edges(*, ages: tuple[int, ...]) -> frozendict[RegimeName, Transition]:
    """Declare each living regime's outgoing edges by their law.

    The law's age schedule names each destination at the source ages that reach
    it. `dead` has no outgoing edges and is therefore terminal.
    """
    return frozendict(
        {
            name: Transition(law=_HIS_LAWS[spec.his](name, ages=ages))
            for name, spec in REGIME_SPECS.items()
        }
    )
