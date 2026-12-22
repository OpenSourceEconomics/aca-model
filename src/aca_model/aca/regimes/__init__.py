"""ACA regime construction: applies ACA overrides to baseline regimes."""

import functools
import inspect

from jax.typing import ArrayLike
from lcm import DiscreteGrid, Regime
from lcm.regime import FunctionEntry
from lcm.typing import FunctionName, RegimeName

from aca_model.aca.health_insurance import PolicyVariant
from aca_model.aca.regimes._overrides import apply_aca_overrides
from aca_model.baseline.health_insurance import BuyPrivate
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
    """Build all 19 regimes with ACA policy overrides."""
    regimes = baseline_build_all_regimes(
        grid_config=grid_config,
        pia_aime_grid=pia_aime_grid,
        wage_params=wage_params,
        pref_type_grid=pref_type_grid,
        solver=solver,
        consumption_dollars_points=consumption_dollars_points,
    )
    result = {}
    for name, regime in regimes.items():
        if name == "dead":
            result[name] = regime
            continue
        spec = REGIME_SPECS[name]
        functions = apply_aca_overrides(frozendict(regime.functions), spec, policy)
        if "buy_private" not in regime.actions:
            functions = _bind_fixed_buy_private(functions)
        result[name] = regime.replace(functions=functions)
    return frozendict(result)


def _bind_fixed_buy_private(
    functions: frozendict[FunctionName, FunctionEntry],
) -> frozendict[FunctionName, FunctionEntry]:
    """Bind `buy_private` to its fixed level in every function reading it.

    A regime that fixes `buy_private` (the NBEGM slice) carries no
    `buy_private` action, so an ACA-swapped function reading it would surface
    the argument as a free parameter in the params template. Binding at the
    swap site keeps the fixed-level semantics of the baseline builder for
    every consumer, present and future.
    """
    return frozendict(
        {
            name: functools.partial(func, buy_private=BuyPrivate.yes)
            if callable(func) and "buy_private" in inspect.signature(func).parameters
            else func
            for name, func in functions.items()
        }
    )
