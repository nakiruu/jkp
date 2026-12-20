"""JKP ret_12_1: Price momentum t-12 to t-1.

Reference:
    Jegadeesh, N., & Titman, S. (1993). "Returns to Buying Winners and Selling
    Losers: Implications for Stock Market Efficiency." Journal of Finance,
    48(1), 65-91.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_ret_12_1",
    "nickname": "Price momentum t-12 to t-1",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\mathrm{RI}_{t-21}}{\mathrm{RI}_{t-252}} - 1",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ret_12_1` (HXZ: `R11`). Cumulative return from "
        "t-12 months (252 trading days) to t-1 month (21 trading days), "
        "skipping the most recent month. JKP group: Momentum; direction: +1; "
        "in-sample period: 1965-1989; Jegadeesh and Titman (1993)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return trailing 12-to-1-month cumulative return."""
    close = panel["close"]
    return safe_div(delay(close, 21), delay(close, 252), positive_denom=True) - 1.0
