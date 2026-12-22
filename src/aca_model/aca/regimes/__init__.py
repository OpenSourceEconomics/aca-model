"""ACA regime construction: baseline regimes with an ACA policy's functions."""

from jax.typing import ArrayLike
from lcm import DiscreteGrid, Regime
from lcm.typing import RegimeName

from aca_model.aca.health_insurance import PolicyVariant
from aca_model.aca.regimes._functions import build_aca_functions
from aca_model.baseline.regimes import SolverName
from aca_model.baseline.regimes import build_all_regimes as baseline_build_all_regimes
from aca_model.baseline.regimes._common import REGIME_SPECS
from aca_model.config import GridConfig
from aca_model.typing import WageParams


def build_all_regimes(
    *,
    policy: PolicyVariant,
    grid_config: GridConfig,
    pia_aime_grid: ArrayLike,
    wage_params: WageParams,
    pref_type_grid: DiscreteGrid,
    solver: SolverName = "brute_force",
    consumption_dollars_points: tuple[float, ...] | None = None,
) -> frozendict[RegimeName, Regime]:
    """Build all 19 regimes under an ACA policy."""
    regimes = baseline_build_all_regimes(
        grid_config=grid_config,
        pia_aime_grid=pia_aime_grid,
        wage_params=wage_params,
        pref_type_grid=pref_type_grid,
        solver=solver,
        consumption_dollars_points=consumption_dollars_points,
    )
    return frozendict(
        {
            name: regime
            if name == "dead"
            else regime.replace(
                functions=build_aca_functions(
                    baseline=frozendict(regime.functions),
                    spec=REGIME_SPECS[name],
                    policy=policy,
                )
            )
            for name, regime in regimes.items()
        }
    )
