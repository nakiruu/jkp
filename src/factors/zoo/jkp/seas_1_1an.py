"""JKP seas_1_1an: Year 1-lagged return, annual.

Reference:
    Heston, S. L., & Sadka, R. (2008). "Seasonality in the Cross-Section of
    Stock Returns." Journal of Financial Economics, 87(2), 418-445.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, simple_ret

__alpha_meta__ = {
    "id": "jkp_seas_1_1an",
    "nickname": "Year 1-lagged return, annual",
    "theme": ["momentum"],
    "formula_latex": r"r^{(21)}_{t-252}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 274,
    "notes": (
        "JKP characteristic `seas_1_1an` (HXZ: `R1a`). Same-calendar-month "
        "21-trading-day return lagged 1 year (252 trading days). JKP group: "
        "INTANGIBLES; direction: +1; in-sample period: 1965-2002; "
        "Heston and Sadka (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return same-calendar-month 21-day return from 1 year ago."""
    ret_1m = simple_ret(panel["close"], periods=21)
    return delay(ret_1m, 252)
