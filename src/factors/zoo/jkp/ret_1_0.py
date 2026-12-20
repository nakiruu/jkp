"""JKP ret_1_0: Short-term reversal (prior 1-month return).

Reference:
    Jegadeesh, N. (1990). "Evidence of Predictable Behavior of Security
    Returns." Journal of Finance, 45(3), 881-898.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_ret_1_0",
    "nickname": "Short-term reversal",
    "theme": ["reversal"],
    "formula_latex": r"\frac{\mathrm{RI}_{t}}{\mathrm{RI}_{t-21}} - 1",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `ret_1_0` (HXZ: `Srev`). Trailing 1-month (21 "
        "trading days) total return from adjusted close prices. JKP group: "
        "TRADING FRICTIONS; direction: -1 (past 1-month losers outperform); "
        "in-sample period: 1929-1982; Jegadeesh (1990)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return trailing 21-trading-day simple return."""
    close = panel["close"]
    return safe_div(close, delay(close, 21), positive_denom=True) - 1.0
