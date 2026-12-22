"""Helpers for driving pylcm's simulate across a non-positional id index.

pylcm assigns each simulated agent a positional `agent_id` (`0..n-1`) and,
when given a DataFrame of initial conditions, scatters each regime group's
state values into the result arrays *by the group's index labels*. A seed
indexed by anything other than a dense `[0, n)` range — e.g. HRS person ids —
therefore indexes out of bounds, and the original id never reaches the output.

These helpers wrap that boundary: reset the seed to a dense range just before
simulating, and map the positional `agent_id` back to the caller's ids just
after.
"""

from fractions import Fraction

import numpy as np
import pandas as pd
from numpy.typing import NDArray

# An admissible `(age, regime_name)` start.
type InitialNode = tuple[int | float | Fraction, str]


def create_dense_starts(
    *,
    initial_nodes: frozenset[InitialNode],
    initial_conditions: pd.DataFrame,
) -> tuple[pd.DataFrame, NDArray[np.generic]]:
    """Return the admissible starts on a dense agent index, and the caller's ids.

    Args:
        initial_nodes: Admissible `(age, regime_name)` pairs, the model's
            `graph.initial_nodes`.
        initial_conditions: Seed DataFrame indexed by the caller's agent ids
            (any index — typically the HRS person id).

    Returns:
        Tuple of the seed to pass to `Model.simulate` and the original id array
        aligned to `agent_id` — position `i` holds the id of the agent pylcm
        labels `agent_id == i`. Pass it to `restore_agent_ids` to recover the
        ids on the result panel.

    """
    admissible = select_admissible_starts(
        initial_nodes=initial_nodes, initial_conditions=initial_conditions
    )
    return admissible.reset_index(drop=True), np.asarray(admissible.index)


def select_admissible_starts(
    *, initial_nodes: frozenset[InitialNode], initial_conditions: pd.DataFrame
) -> pd.DataFrame:
    """Keep the rows that start at or before the model's last admissible start age.

    Rows older than every age in `initial_nodes` are outside the sample
    the model is meant to simulate and are dropped. Every kept row must start at
    an admissible `(age, regime_name)` pair; any other kept row raises.

    Args:
        initial_nodes: Admissible `(age, regime_name)` pairs, the model's
            `graph.initial_nodes`.
        initial_conditions: Seed DataFrame with `age` and `regime_name` columns.

    Returns:
        The rows of `initial_conditions` inside the model's entry ages.

    Raises:
        ValueError: If a kept row starts at a pair outside `initial_nodes`.

    """
    admitted = {(float(age), regime) for age, regime in initial_nodes}
    last_entry_age = max(age for age, _ in admitted)
    kept = initial_conditions.loc[initial_conditions["age"] <= last_entry_age]
    pairs = frozenset(zip(kept["age"].astype(float), kept["regime_name"], strict=True))
    _fail_if_starts_not_admitted(refused=pairs - admitted)
    return kept


def _fail_if_starts_not_admitted(*, refused: frozenset[tuple[float, str]]) -> None:
    if refused:
        msg = f"Initial conditions start at inadmissible pairs: {sorted(refused)}"
        raise ValueError(msg)


def restore_agent_ids(
    panel: pd.DataFrame,
    original_ids: NDArray[np.generic],
    *,
    id_col: str = "id",
) -> pd.DataFrame:
    """Map a result panel's positional `agent_id` back to the caller's ids.

    Args:
        panel: Simulation result DataFrame carrying a positional `agent_id`
            column (`0..n-1`).
        original_ids: Original ids aligned to `agent_id`, as returned by
            `create_dense_starts`.
        id_col: Name of the column to add with the restored ids.

    Returns:
        A copy of `panel` with the restored id column added.

    """
    return panel.assign(**{id_col: original_ids[panel["agent_id"].to_numpy()]})
