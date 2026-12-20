"""JKP rskew_21d: Total skewness (21 trading days).

Reference:
    Bali, T. G., Engle, R. F., & Murray, S. (2016). Empirical Asset Pricing:
    The Cross Section of Stock Returns. John Wiley & Sons.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import simple_ret, ts_skew

__alpha_meta__ = {
    "id": "jkp_rskew_21d",
    "nickname": "Total skewness",
    "theme": ["volatility"],
    "formula_latex": r"\mathrm{Skew}_{21d}(r_{i,t})",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `rskew_21d` (HXZ: `Ts`). Sample skewness of daily "
        "simple returns over the trailing 21 trading days. JKP group: TRADING "
        "FRICTIONS; direction: -1; in-sample period: 1925-2012; Bali, Engle "
        "and Murray (2016)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day rolling skewness of daily returns."""
    return ts_skew(simple_ret(panel["close"]), window=21, min_periods=15)
