"""JKP ret_60_12: Long-term reversal (prior 60-to-12 month return).

Reference:
    De Bondt, W. F. M., & Thaler, R. (1985). "Does the Stock Market Overreact?"
    Journal of Finance, 40(3), 793-805.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_ret_60_12",
    "nickname": "Long-term reversal",
    "theme": ["value", "reversal"],
    "formula_latex": r"\frac{\mathrm{RI}_{t-252}}{\mathrm{RI}_{t-1260}} - 1",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1261,
    "notes": (
        "JKP characteristic `ret_60_12` (HXZ: `Rev`). Cumulative return from "
        "t-60 months (1260 trading days) to t-12 months (252 trading days) "
        "using adjusted close prices. JKP group: VALUE; direction: -1 (past "
        "long-term losers outperform); in-sample period: 1926-1982; De Bondt "
        "and Thaler (1985)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cumulative return from t-1260 to t-252 trading days."""
    close = panel["close"]
    return safe_div(delay(close, 252), delay(close, 1260), positive_denom=True) - 1.0
