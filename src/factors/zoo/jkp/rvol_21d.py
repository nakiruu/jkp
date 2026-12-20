"""JKP rvol_21d: Return volatility (total volatility, 21 days).

Reference:
    Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). "The Cross-Section
    of Volatility and Expected Returns." Journal of Finance, 61(1), 259-299.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import simple_ret, ts_std

__alpha_meta__ = {
    "id": "jkp_rvol_21d",
    "nickname": "Return volatility",
    "theme": ["volatility"],
    "formula_latex": r"\sigma_{21d}(r_{i,t})",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `rvol_21d` (HXZ: `Tv`). Standard deviation of daily "
        "simple returns over the trailing 21 trading days. JKP group: TRADING "
        "FRICTIONS; direction: -1; in-sample period: 1963-2000; Ang et al. (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day rolling standard deviation of daily returns."""
    return ts_std(simple_ret(panel["close"]), window=21, min_periods=15)
