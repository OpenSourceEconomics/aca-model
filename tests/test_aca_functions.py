"""An ACA regime equals its baseline regime except where the policy changes it."""

import dataclasses
import functools

import pytest
from lcm import DiscreteGrid, Phased, Regime
from lcm.regime import FunctionEntry

from aca_model.aca.health_insurance import PolicyVariant
from aca_model.aca.regimes import build_all_regimes as build_all_aca_regimes
from aca_model.agent.preferences import BenchmarkPrefType
from aca_model.baseline.regimes import REGIME_SPECS, SolverName, build_all_regimes
from aca_model.benchmark import get_benchmark_params
from aca_model.config import BENCHMARK_GRID_CONFIG

_SURTAXES = frozenset({"after_tax_income", "after_tax_income_before_aca_surtaxes"})
_MEDICAID_EXPANSION = frozenset({"aca_magi", "is_medicaid_eligible"})
_MARKET_REFORM = frozenset(
    {
        "cash_on_hand",
        "cost_sharing_bracket",
        "cost_sharing_scale",
        "hic_premium_subsidy",
        "plan_premium",
        "predicted_hcc_insurer",
        "premium_default",
        "primary_oop",
        "private_premium_intercept",
    }
)
_MANDATE = frozenset({"mandate_penalty"})
_REFORMED_REGIMES = frozenset(
    {"nongroup_nomc_inelig_canwork", "nongroup_nomc_choose_canwork"}
)

# Names a policy adds, replaces or drops in every regime.
_CHANGED_EVERYWHERE = {
    PolicyVariant.ACA: _SURTAXES | _MEDICAID_EXPANSION,
    PolicyVariant.ACA_NO_MANDATE: _SURTAXES | _MEDICAID_EXPANSION,
    PolicyVariant.ACA_NO_MEDICAID_EXPANSION: _SURTAXES,
    PolicyVariant.ACA_NO_MEDICAID_EXPANSION_NO_MANDATE: _SURTAXES,
    PolicyVariant.ACA_ONLY_MEDICAID_EXPANSION: _SURTAXES | _MEDICAID_EXPANSION,
}
# Names it changes on top in the non-group regimes before Medicare.
_CHANGED_IN_REFORMED_REGIMES = {
    PolicyVariant.ACA: _MARKET_REFORM | _MANDATE,
    PolicyVariant.ACA_NO_MANDATE: _MARKET_REFORM,
    PolicyVariant.ACA_NO_MEDICAID_EXPANSION: _MARKET_REFORM | _MANDATE,
    PolicyVariant.ACA_NO_MEDICAID_EXPANSION_NO_MANDATE: _MARKET_REFORM,
    PolicyVariant.ACA_ONLY_MEDICAID_EXPANSION: frozenset(),
}


def _changed(*, policy: PolicyVariant, regime_name: str) -> frozenset[str]:
    """Names of the functions that differ between the ACA and the baseline regime."""
    if regime_name in _REFORMED_REGIMES:
        return _CHANGED_EVERYWHERE[policy] | _CHANGED_IN_REFORMED_REGIMES[policy]
    return _CHANGED_EVERYWHERE[policy]


def _functions(regime: Regime) -> dict[str, tuple[FunctionEntry, ...]]:
    """A regime's functions, a phased one as its solve and simulate variants.

    Two `Phased` objects with the same variants do not compare equal.
    """
    return {
        name: (func.solve, func.simulate) if isinstance(func, Phased) else (func,)
        for name, func in regime.functions.items()
    }


@functools.cache
def _regimes(
    *, policy: PolicyVariant | None, solver: SolverName, subtract_hcc_bill: bool
) -> frozendict[str, Regime]:
    fixed_params, wage_params, _ = get_benchmark_params(model=None)
    build = (
        build_all_regimes
        if policy is None
        else functools.partial(build_all_aca_regimes, policy=policy)
    )
    return build(
        grid_config=dataclasses.replace(
            BENCHMARK_GRID_CONFIG, subtract_hcc_bill=subtract_hcc_bill
        ),
        pia_aime_grid=fixed_params["pia_aime_grid"],
        wage_params=wage_params,
        pref_type_grid=DiscreteGrid(category_class=BenchmarkPrefType),
        solver=solver,
    )


@pytest.mark.parametrize(
    ("solver", "subtract_hcc_bill"),
    [("brute_force", True), ("brute_force", False), ("nbegm", False)],
)
@pytest.mark.parametrize("policy", list(PolicyVariant))
@pytest.mark.parametrize("regime_name", list(REGIME_SPECS))
def test_aca_regime_keeps_every_baseline_function_the_policy_does_not_change(
    regime_name: str,
    policy: PolicyVariant,
    solver: SolverName,
    *,
    subtract_hcc_bill: bool,
) -> None:
    """Outside the policy's own changes, both regimes have the same functions."""
    build = functools.partial(
        _regimes, solver=solver, subtract_hcc_bill=subtract_hcc_bill
    )
    changed = _changed(policy=policy, regime_name=regime_name)
    aca, baseline = (
        {
            name: func
            for name, func in _functions(build(policy=variant)[regime_name]).items()
            if name not in changed
        }
        for variant in (policy, None)
    )
    assert aca == baseline


@pytest.mark.parametrize("policy", list(PolicyVariant))
@pytest.mark.parametrize("regime_name", list(REGIME_SPECS))
def test_aca_regime_differs_in_every_function_the_policy_changes(
    regime_name: str, policy: PolicyVariant
) -> None:
    """Every name listed as changed is added, replaced or dropped by the policy."""
    build = functools.partial(_regimes, solver="brute_force", subtract_hcc_bill=True)
    aca = _functions(build(policy=policy)[regime_name])
    baseline = _functions(build(policy=None)[regime_name])
    unchanged = {
        name
        for name in _changed(policy=policy, regime_name=regime_name)
        if aca.get(name) == baseline.get(name)
    }
    assert unchanged == set()


@pytest.mark.parametrize("policy", list(PolicyVariant))
@pytest.mark.parametrize(
    "slot", ["states", "actions", "constraints", "state_transitions"]
)
def test_aca_regimes_declare_the_baseline_slots(
    slot: str, policy: PolicyVariant
) -> None:
    """The policy changes functions only: every other slot has the baseline's names."""
    build = functools.partial(_regimes, solver="brute_force", subtract_hcc_bill=True)
    aca, baseline = (
        {name: set(getattr(regime, slot)) for name, regime in regimes.items()}
        for regimes in (build(policy=policy), build(policy=None))
    )
    assert aca == baseline
