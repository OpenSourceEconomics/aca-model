"""Type aliases shared by the modules that build and parameterize the model."""

from typing import Any

import numpy as np
import pandas as pd
from jax import Array

# Keyword arguments of `lcm.Model`, by name.
type ModelSpec = frozendict[str, Any]  # noqa: PAN002 - every `lcm.Model` argument has its own type

# Parameters by name, nested by regime and function.
type ParamsTree = frozendict[str, Any]  # noqa: PAN002 - unpickled, nested to varying depth

# The wage profile that sizes the asset grid, by parameter name.
type WageParams = frozendict[str, float | np.ndarray | Array | pd.Series]
