"""JKP prc_highprc_252d: Current price to high price over last year (52-week high).

Reference:
    George, T. J., & Hwang, C.-Y. (2004). "The 52-Week High and Momentum
    Investing." Journal of Finance, 59(5), 2145-2176.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_max

__alpha_meta__ = {
    "id": "jkp_prc_highprc_252d",
    "nickname": "Current price to high price over last year",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\mathrm{PRC}_{t}}{\max_{0 \le s < 252} \mathrm{PRC}_{t-s}}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 120,
    "notes": (
        "JKP characteristic `prc_highprc_252d` (HXZ: `52w`). Ratio of current "
        "close price to trailing 252-trading-day maximum close price. JKP "
        "group: Momentum; direction: +1; in-sample period: 1963-2001; George "
        "and Hwang (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return current close price divided by 252-day rolling high price."""
    close = panel["close"]
    high_252 = ts_max(close, 252, min_periods=120)
    return safe_div(close, high_252, positive_denom=True)
