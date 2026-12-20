"""JKP seas_2_5an: Years 2-5 lagged returns, annual.

Reference:
    Heston, S. L., & Sadka, R. (2008). "Seasonality in the Cross-Section of
    Stock Returns." Journal of Financial Economics, 87(2), 418-445.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import delay, safe_div, simple_ret

__alpha_meta__ = {
    "id": "jkp_seas_2_5an",
    "nickname": "Years 2-5 lagged returns, annual",
    "theme": ["momentum"],
    "formula_latex": r"\frac{1}{4}\sum_{k=2}^{5} r^{(21)}_{t-252k}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 526,
    "notes": (
        "JKP characteristic `seas_2_5an` (HXZ: `R[2, 5] a`). Average of "
        "same-calendar-month 21-trading-day returns at lags 2 to 5 years "
        "(k*252 trading days). JKP group: INTANGIBLES; direction: +1; "
        "in-sample period: 1965-2002; Heston and Sadka (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return mean of same-calendar-month monthly returns over years 2-5."""
    ret_1m = simple_ret(panel["close"], periods=21)
    lags = [delay(ret_1m, k * 252) for k in range(2, 6)]
    total = sum(df.fillna(0.0) for df in lags)
    count = sum(df.notna().astype(np.float64) for df in lags)
    return safe_div(total, count, positive_denom=True)
