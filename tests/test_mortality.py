"""Tests for health-dependent mortality and the terminal age."""

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

from aca_model.agent.labor_market import LaborSupply
from aca_model.baseline.regimes._common import (
    ENTRY_REGIMES,
    REGIME_SPECS,
    RegimeId,
    make_targets,
    reachable_regimes,
    select_horizon_params,
    select_target_for_age,
    transition_ages,
)
from aca_model.baseline.regimes._nongroup import (
    _make_transition_canwork as nongroup_canwork,
)
from aca_model.baseline.regimes._nongroup import (
    _make_transition_forcedout as nongroup_forcedout,
)
from aca_model.baseline.regimes._retiree import (
    _make_transition_canwork as retiree_canwork,
)
from aca_model.baseline.regimes._retiree import (
    _make_transition_forcedout as retiree_forcedout,
)
from aca_model.baseline.regimes._tied import _make_transition_canwork as tied_canwork
from aca_model.config import MODEL_AGES, MODEL_CONFIG, model_ages

N_PERIODS = MODEL_CONFIG.end_age - MODEL_CONFIG.start_age
# Survival by (period, health): distinct per health state.
SURVIVAL = jnp.tile(jnp.array([0.90, 0.95, 0.99]), (N_PERIODS, 1))
# P(disabled next period | health); inert for the working households here.
PROB_DISABLED = jnp.zeros((N_PERIODS, 3))


def _tied(health: int) -> jnp.ndarray:
    own, ng = make_targets("tied_nomc_inelig_canwork")
    return tied_canwork(own=own, ng=ng, ages=MODEL_AGES)(
        age=jnp.int32(55),
        period=jnp.int32(4),
        health=jnp.int32(health),
        labor_supply=jnp.array(LaborSupply.h2000),
        prob_disabled_next=PROB_DISABLED,
        is_ssi_eligible=jnp.array(False),
        survival_probs=SURVIVAL,
    )


def _retiree(health: int) -> jnp.ndarray:
    own, ng = make_targets("retiree_nomc_inelig_canwork")
    return retiree_canwork(own=own, ng=ng, ages=MODEL_AGES)(
        age=jnp.int32(55),
        period=jnp.int32(4),
        health=jnp.int32(health),
        labor_supply=jnp.array(LaborSupply.h2000),
        prob_disabled_next=PROB_DISABLED,
        is_ssi_eligible=jnp.array(False),
        survival_probs=SURVIVAL,
    )


def _retiree_forcedout(health: int) -> jnp.ndarray:
    own, ng = make_targets("retiree_oamc_forced_forcedout")
    return retiree_forcedout(gets_medicare=True, own=own, ng=ng, ages=MODEL_AGES)(
        age=jnp.int32(80),
        period=jnp.int32(29),
        health=jnp.int32(health),
        is_ssi_eligible=jnp.array(False),
        survival_probs=SURVIVAL,
    )


def _nongroup(health: int) -> jnp.ndarray:
    own, _ng = make_targets("nongroup_nomc_inelig_canwork")
    return nongroup_canwork(own=own, ages=MODEL_AGES)(
        age=jnp.int32(55),
        period=jnp.int32(4),
        health=jnp.int32(health),
        labor_supply=jnp.array(LaborSupply.h2000),
        prob_disabled_next=PROB_DISABLED,
        survival_probs=SURVIVAL,
    )


def _nongroup_forcedout(health: int) -> jnp.ndarray:
    own, _ng = make_targets("nongroup_oamc_forced_forcedout")
    return nongroup_forcedout(gets_medicare=True, own=own, ages=MODEL_AGES)(
        age=jnp.int32(80),
        period=jnp.int32(29),
        health=jnp.int32(health),
        survival_probs=SURVIVAL,
    )


@pytest.mark.parametrize(
    "transition",
    [_tied, _retiree, _retiree_forcedout, _nongroup, _nongroup_forcedout],
)
@pytest.mark.parametrize(("health", "expected_death"), [(0, 0.10), (1, 0.05)])
def test_death_probability_is_one_minus_survival_at_current_health(
    transition: Callable[[int], Any], health: int, expected_death: float
) -> None:
    """The dead regime gets `1 - survival_probs[period, health]`."""
    probs = transition(health)
    np.testing.assert_allclose(probs[RegimeId.dead], expected_death, atol=1e-12)


def test_survivor_at_94_moves_to_forcedout_regime_at_95() -> None:
    """95 is an age at which people can be alive."""
    own, _ng = make_targets("nongroup_oamc_forced_forcedout")
    target = select_target_for_age(95, True, own)
    assert int(target) == int(RegimeId.nongroup_oamc_forced_forcedout)


def test_everybody_is_dead_at_96() -> None:
    """Nobody is alive at `end_age` (96)."""
    own, _ng = make_targets("nongroup_oamc_forced_forcedout")
    target = select_target_for_age(MODEL_CONFIG.end_age, True, own)
    assert int(target) == int(RegimeId.dead)


@pytest.mark.parametrize(
    "regime", ["nongroup_oamc_forced_forcedout", "retiree_oamc_forced_forcedout"]
)
def test_forcedout_regimes_are_active_at_95(regime: str) -> None:
    """The work-forced-out regimes are active through the last alive age, 95."""
    assert transition_ages(REGIME_SPECS[regime])[-1] == 95


def test_everybody_is_dead_at_a_shorter_final_age() -> None:
    """A survivor of age 52 in a model ending at 53 moves to `dead`."""
    own, _ng = make_targets("retiree_nomc_inelig_canwork")
    target = select_target_for_age(53, True, own, final_age=53)
    assert int(target) == int(RegimeId.dead)


def test_entry_regime_has_no_transition_at_a_shorter_final_age() -> None:
    """With ages 51-53 the entry regimes transition at 51 and 52 only."""
    spec = REGIME_SPECS["retiree_nomc_inelig_canwork"]
    assert transition_ages(spec, ages=model_ages(final_age=53)) == (51, 52)


def test_only_entry_regimes_are_reachable_at_final_age_53() -> None:
    """Ages 51-53 reach only the five pre-claiming, pre-Medicare regimes."""
    assert set(reachable_regimes(ages=model_ages(final_age=53))) == set(ENTRY_REGIMES)


@pytest.mark.parametrize(
    ("final_age", "expected"),
    [
        (53, {"retiree_nomc_inelig_canwork", "medicare_age"}),
        (
            63,
            {
                "retiree_nomc_inelig_canwork",
                "retiree_nomc_choose_canwork",
                "medicare_age",
                "normal_retirement_age",
            },
        ),
    ],
)
def test_select_horizon_params_keeps_what_the_horizon_reaches(
    final_age: int, expected: set[str]
) -> None:
    """Unreachable regimes' entries, and claiming params before 62, are left out."""
    params = frozendict(
        {
            "retiree_nomc_inelig_canwork": 1,
            "retiree_nomc_choose_canwork": 2,
            "retiree_oamc_forced_forcedout": 3,
            "medicare_age": 4,
            "normal_retirement_age": 5,
        }
    )
    selected = select_horizon_params(
        params=params, ages=model_ages(final_age=final_age)
    )
    assert set(selected) == expected


def test_model_ages_end_at_final_age() -> None:
    """A final age of 53 gives the ages 51, 52 and 53."""
    assert model_ages(final_age=53) == (51, 52, 53)


@pytest.mark.parametrize("final_age", [51, 97])
def test_model_ages_rejects_final_age_outside_the_data(final_age: int) -> None:
    """The final age must leave a living period and lie within the data."""
    with pytest.raises(ValueError, match=f"got {final_age}"):
        model_ages(final_age=final_age)


def test_model_ages_run_from_51_through_96() -> None:
    """The age grid spans 51 to 96; 96 is the age at which everybody is dead."""
    assert (MODEL_AGES[0], MODEL_AGES[-1], len(MODEL_AGES)) == (51, 96, 46)
