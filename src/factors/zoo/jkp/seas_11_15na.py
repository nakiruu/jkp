"""JKP seas_11_15na: Years 11-15 lagged returns, nonannual.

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
    "id": "jkp_seas_11_15na",
    "nickname": "Years 11-15 lagged returns, nonannual",
    "theme": ["reversal"],
    "formula_latex": r"\frac{1}{55}\sum_{k=11}^{15}\sum_{m=1}^{11} r^{(21)}_{t-252(k-1)-21m}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 2563,
    "notes": (
        "JKP characteristic `seas_11_15na` (HXZ: `R[11, 15] n`). Average of "
        "the 55 nonannual 21-trading-day monthly returns over years 11 to 15. "
        "JKP group: INTANGIBLES; direction: -1; in-sample period: 1965-2002; "
        "Heston and Sadka (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return mean of the 55 nonannual monthly returns over years 11-15."""
    ret_1m = simple_ret(panel["close"], periods=21)
    lags = [
        delay(ret_1m, (k - 1) * 252 + m * 21)
        for k in range(11, 16)
        for m in range(1, 12)
    ]
    total = sum(df.fillna(0.0) for df in lags)
    count = sum(df.notna().astype(np.float64) for df in lags)
    return safe_div(total, count, positive_denom=True)
