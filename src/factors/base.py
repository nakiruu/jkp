"""Alpha Zoo base types and operators.

Operators act on wide ``pd.DataFrame`` panels where ``index = trading_date``
(DatetimeIndex) and ``columns = instrument_code`` (str). Every factor
``compute(panel)`` returns a float64 DataFrame of the same shape with NaN
preserved for missing data and +/- inf replaced by NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Alpha:
    """Lightweight handle for a registered factor."""

    id: str
    zoo: str
    module_path: str
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AlphaCompute(Protocol):
    """Structural protocol every factor ``.py`` module satisfies."""

    def __call__(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame: ...


def as_clean_float(df: pd.DataFrame) -> pd.DataFrame:
    """Return a float64 DataFrame with +/- inf replaced by NaN."""
    out = df if df.dtypes.eq(np.float64).all() else df.astype(np.float64)
    return out.replace([np.inf, -np.inf], np.nan)
