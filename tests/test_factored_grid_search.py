"""`FactoredGridSearch` returns the values of `GridSearch` on the retirement model."""

from dataclasses import replace

import numpy as np
from lcm import DiscreteGrid

from aca_model.agent.preferences import BenchmarkPrefType
from aca_model.benchmark import create_benchmark_model, get_benchmark_params
from aca_model.config import BENCHMARK_GRID_CONFIG

# Ages 51-53: two living periods and the age at which everybody is dead.
_FINAL_AGE = 53
# Every continuous grid at a small size, so both solves fit a CI runner.
_GRID_CONFIG = replace(
    BENCHMARK_GRID_CONFIG,
    n_assets_gridpoints=3,
    aime_points_per_segment=(2, 2, 2, 2),
    n_consumption_dollars_gridpoints=4,
    n_wage_res_gridpoints=2,
)


def _solve(*, factored_grid_search: bool) -> dict[tuple[int, str], np.ndarray]:
    model = create_benchmark_model(
        pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
        grid_config=_GRID_CONFIG,
        final_age=_FINAL_AGE,
        factored_grid_search=factored_grid_search,
    )
    _, _, params = get_benchmark_params(model=model, final_age=_FINAL_AGE)
    solution = model.solve(params=params, log_level="off")
    return {
        (period, name): np.asarray(array)
        for period, regimes in solution.values.items()
        for name, array in regimes.items()
    }


def test_factored_grid_search_reproduces_grid_search_values() -> None:
    """Every regime's value function agrees between the two grid searches."""
    expected = _solve(factored_grid_search=False)
    actual = _solve(factored_grid_search=True)
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        np.testing.assert_allclose(actual[key], values, rtol=1e-9, err_msg=str(key))
