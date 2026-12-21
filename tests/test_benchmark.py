"""Integration test: the benchmark-sized baseline solves + simulates end-to-end."""

import numpy as np
import pytest
from lcm import (
    DiscreteGrid,
    GridBreakpoint,
    IrregSpacedGrid,
    Model,
    PiecewiseLinSpacedGrid,
    RouwenhorstAR1Process,
)
from lcm.solvers import FactoredGridSearch, GridSearch

from aca_model.agent.preferences import BenchmarkPrefType
from aca_model.baseline.regimes import REGIME_SPECS
from aca_model.benchmark import (
    create_benchmark_model,
    get_benchmark_initial_conditions,
    get_benchmark_params,
)


def test_benchmark_model_builds_with_the_current_pylcm_grid_api(
    benchmark_model: Model,
) -> None:
    """The frozen benchmark preserves its state and action grid extents."""
    model = benchmark_model

    aime = model.user_regimes["retiree_nomc_inelig_canwork"].states["aime"]
    assert isinstance(aime, PiecewiseLinSpacedGrid)
    assert all(isinstance(point, GridBreakpoint) for point in aime.breakpoints)
    assert all(point.owner == "right" for point in aime.breakpoints)
    assert aime.n_points == 38
    regime = model.user_regimes["retiree_nomc_inelig_canwork"]
    assert len(model.user_regimes) == 19
    assert model.n_periods == 46
    assets = regime.states["assets"]
    wage_res = regime.states["log_ft_wage_res"]
    pref_type = regime.states["pref_type"]
    consumption = regime.actions["consumption_dollars"]
    assert isinstance(assets, IrregSpacedGrid)
    assert isinstance(wage_res, RouwenhorstAR1Process)
    assert isinstance(pref_type, DiscreteGrid)
    assert isinstance(consumption, IrregSpacedGrid)
    assert assets.n_points == 3
    assert wage_res.n_points == 3
    assert len(pref_type.categories) == 2
    assert consumption.n_points == 5


def test_benchmark_model_with_final_age_53_has_three_periods() -> None:
    """Ages 51, 52 and 53 make three periods; everybody is dead at 53."""
    model = create_benchmark_model(
        pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType), final_age=53
    )
    assert model.n_periods == 3


@pytest.mark.long_running
def test_benchmark_model_simulates_end_to_end(benchmark_model: Model) -> None:
    n_agents = 20
    model = benchmark_model
    _, _, params = get_benchmark_params(model=model)
    initial_conditions = get_benchmark_initial_conditions(
        model=model, n_agents=n_agents, seed=0
    )

    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level="off",
    )

    df = result.to_dataframe(terminal_rows="all")
    assert len(df) == n_agents * model.n_periods
    # Period 0 rows reflect initial conditions — no NaN in continuous states.
    period_0 = df.loc[df["period"] == 0]
    assert not period_0[["assets", "aime", "value"]].isna().any().any()


@pytest.mark.long_running
def test_benchmark_panel_exposes_hic_premium_and_wage_targets(
    benchmark_model: Model,
) -> None:
    """`hic_premium` and `wage` are computable simulate targets.

    The MSM estimation matches `hic_private_premium_*` and `wage_growth_*`
    moments, so the simulated panel must carry the premium each agent pays
    (defined in every living regime) and the wage rate of workers (defined
    in can-work regimes). Both are DAG functions exposed through
    `to_dataframe(additional_targets=...)`; dead/forced-out rows that lack a
    target get NaN, alive/worker rows carry a finite value.
    """
    n_agents = 20
    model = benchmark_model
    _, _, params = get_benchmark_params(model=model)
    initial_conditions = get_benchmark_initial_conditions(
        model=model, n_agents=n_agents, seed=0
    )

    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level="off",
    )

    df = result.to_dataframe(additional_targets=["hic_premium", "wage"])
    assert {"hic_premium", "wage"}.issubset(df.columns)

    # Every alive agent pays a finite, non-negative premium.
    alive = df.loc[df["regime_name"] != "dead"]
    assert alive["hic_premium"].notna().all()
    assert (alive["hic_premium"].to_numpy() >= 0).all()

    # The wage rate is exp(...) > 0 wherever it is defined (can-work rows),
    # and it is defined for at least some of the panel.
    defined_wage = df.loc[df["wage"].notna(), "wage"].to_numpy()
    assert len(defined_wage) > 0
    assert (defined_wage > 0).all()


@pytest.mark.long_running
def test_benchmark_model_offers_uncompensated_care_targets(
    benchmark_model: Model,
) -> None:
    """Transfers, the floor and the health-cost covariates can be added to the panel.

    Uncompensated care is the part of `transfers` above
    `consumption_dollars_floor`. Total health costs depend on the next period's
    shocks, so they are rebuilt from `is_married`, `good_health` and the shock
    states rather than offered as a target.
    """
    model = benchmark_model
    _, _, params = get_benchmark_params(model=model)
    result = model.simulate(
        params=params,
        initial_conditions=get_benchmark_initial_conditions(
            model=model, n_agents=2, seed=0
        ),
        log_level="off",
    )
    assert {
        "transfers",
        "consumption_dollars_floor",
        "is_married",
        "good_health",
    } <= set(result.available_targets)


@pytest.mark.long_running
def test_benchmark_simulate_obeys_borrowing_constraint(benchmark_model: Model) -> None:
    """`consumption_dollars <= max(cash_on_hand, floor)` holds for every alive row.

    The simulator only ever picks feasible actions — the borrowing
    constraint must hold post-hoc on the simulated panel. A regression
    that drops the constraint from a regime, replaces the floor with
    something looser, or lets an action grid skip the floor would
    surface as a row with `consumption_dollars > max(cash_on_hand, floor)`.

    The constraint's RHS is `max(cash_on_hand, floor)` rather than
    `cash_on_hand + transfers`: the additive form rounds short by
    sub-ULP at extreme `|cash_on_hand|`, so the post-hoc check would
    also flip on the same kink.

    Scope — this is the CPU/exact-arithmetic spec, and holds exactly
    there. On GPU at coarse asset grids, a handful of mid-wealth rows can
    show `consumption_dollars > max(cash_on_hand, floor)`: the consumption
    policy interpolated across sparse asset nodes overshoots the exact
    simulated budget by one action-grid cell. That is brute-force
    coarse-grid interpolation noise (the same low-resolution unreliability
    the DC-EGM oracle comparisons exclude), and it disappears at
    production asset resolution — it is not a feasibility regression.

    Such overshoot rows are NOT the consumption-floor segment, and
    must not be mistaken for it: `consumption_dollars_floor` pins the
    single/married floor onto the lowest action-grid points, whereas the
    overshooting rows sit at cash-on-hand far above the floor (so
    `max(cash_on_hand, floor) = cash_on_hand`) and pick an interior
    consumption point, not the floor.
    """
    n_agents = 4
    model = benchmark_model
    _, _, params = get_benchmark_params(model=model)
    initial_conditions = get_benchmark_initial_conditions(
        model=model, n_agents=n_agents, seed=0
    )

    result = model.simulate(
        params=params,
        initial_conditions=initial_conditions,
        log_level="off",
    )

    df = result.to_dataframe(additional_targets=["cash_on_hand", "equivalence_scale"])
    alive = df.loc[df["regime_name"] != "dead"].copy()
    consumption_equiv_floor = float(params["consumption_equiv_floor"])
    floor = consumption_equiv_floor * alive["equivalence_scale"].to_numpy()
    rhs = np.maximum(alive["cash_on_hand"].to_numpy(), floor)
    slack = rhs - alive["consumption_dollars"].to_numpy()
    assert (slack >= 0).all(), (
        f"borrowing_constraint violated on {int((slack < 0).sum())} row(s); "
        f"min slack = {slack.min():.6g}"
    )


def test_initial_conditions_choose_population_size_after_model_construction(
    benchmark_model: Model,
) -> None:
    """One model supports reproducible initial conditions with different row counts."""
    model = benchmark_model
    small = get_benchmark_initial_conditions(model=model, n_agents=2, seed=17)
    repeated = get_benchmark_initial_conditions(model=model, n_agents=2, seed=17)
    large = get_benchmark_initial_conditions(model=model, n_agents=5, seed=17)

    assert small.keys() == repeated.keys() == large.keys()
    for name, values in small.items():
        assert values.shape == (2,)
        assert large[name].shape == (5,)
        np.testing.assert_array_equal(values, repeated[name])
    np.testing.assert_array_equal(small["age"], [51.0, 51.0])
    np.testing.assert_array_equal(small["claimed_ss"], [0, 0])


_LAW_ARGS = ("survival_probs", "prob_disabled_next")


def test_benchmark_law_args_live_under_their_source_edges() -> None:
    """Each source's law arguments sit at `fixed_params["edges"][source]`."""
    fixed_params, _, _ = get_benchmark_params(model=None)
    sources_with_both = {
        source
        for source, args in fixed_params["edges"].items()
        if set(args) == set(_LAW_ARGS)
    }
    sources_with_survival_only = {
        source
        for source, args in fixed_params["edges"].items()
        if set(args) == {"survival_probs"}
    }
    forcedout = {name for name in REGIME_SPECS if name.endswith("_forcedout")}
    assert (sources_with_both, sources_with_survival_only) == (
        set(REGIME_SPECS) - forcedout,
        forcedout,
    )


def test_benchmark_regimes_hold_no_law_args() -> None:
    """No law argument stays under a regime, where it would not reach the law."""
    fixed_params, _, _ = get_benchmark_params(model=None)
    leftovers = [
        (name, arg)
        for name in REGIME_SPECS
        for arg in _LAW_ARGS
        if arg in fixed_params[name]
    ]
    assert leftovers == []


@pytest.mark.parametrize("lottery_contraction", [False, True])
def test_benchmark_regimes_search_grids_with_the_requested_lottery_contraction(
    lottery_contraction: bool,
) -> None:
    """Every benchmark regime solves by grid search with the requested contraction."""
    model = create_benchmark_model(
        pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
        final_age=53,
        lottery_contraction=lottery_contraction,
    )
    assert {regime.solver for regime in model.user_regimes.values()} == {
        GridSearch(lottery_contraction=lottery_contraction)
    }


def test_benchmark_regimes_use_factored_grid_search_when_requested() -> None:
    """Every benchmark regime is solved by `FactoredGridSearch` on request."""
    model = create_benchmark_model(
        pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
        final_age=53,
        factored_grid_search=True,
    )
    assert {regime.solver for regime in model.user_regimes.values()} == {
        FactoredGridSearch()
    }


def test_benchmark_spec_refuses_factored_grid_search_with_lottery_contraction() -> None:
    """`FactoredGridSearch` and `lottery_contraction` exclude each other."""
    with pytest.raises(ValueError, match="excludes lottery_contraction"):
        create_benchmark_model(
            pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
            final_age=53,
            lottery_contraction=True,
            factored_grid_search=True,
        )


def test_factored_grid_search_reproduces_grid_search_values() -> None:
    """Three-period benchmark values agree between the two grid searches."""
    values = {}
    for factored in (False, True):
        model = create_benchmark_model(
            pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
            final_age=53,
            factored_grid_search=factored,
        )
        _, _, params = get_benchmark_params(model=model, final_age=53)
        solution = model.solve(params=params, log_level="off")
        values[factored] = {
            (period, name): np.asarray(array)
            for period, regimes in solution.values.items()
            for name, array in regimes.items()
        }
    assert values[True].keys() == values[False].keys()
    for key, expected in values[False].items():
        np.testing.assert_allclose(values[True][key], expected, rtol=1e-9, err_msg=key)
