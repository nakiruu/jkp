"""JKP rmax1_21d: Maximum daily return (21 trading days).

Reference:
    Bali, T. G., Cakici, N., & Whitelaw, R. F. (2011). "Maxing Out: Stocks as
    Lotteries and the Cross-Section of Expected Returns." Journal of Financial
    Economics, 99(2), 427-446.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import simple_ret, ts_max

__alpha_meta__ = {
    "id": "jkp_rmax1_21d",
    "nickname": "Maximum daily return",
    "theme": ["volatility", "sentiment"],
    "formula_latex": r"\max_{0 \le s < 21} r_{i,t-s}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `rmax1_21d` (HXZ: `Mdr`). Maximum daily simple "
        "return over the trailing 21 trading days. JKP group: TRADING "
        "FRICTIONS; direction: -1; in-sample period: 1962-2005; Bali, Cakici "
        "and Whitelaw (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return trailing 21-day maximum daily return."""
    return ts_max(simple_ret(panel["close"]), window=21, min_periods=15)
