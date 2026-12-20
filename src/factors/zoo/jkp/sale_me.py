"""JKP sale_me: Sales-to-market.

Reference:
    Barbee, W. C., Mukherji, S., & Raines, G. A. (1996). "Do Sales-Price and
    Debt-Equity Explain Stock Returns Better than Book-Market and Firm Size?"
    Financial Analysts Journal, 52(2), 56-60.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_sale_me",
    "nickname": "Sales-to-market",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{SALE}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:revenue", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `sale_me` (HXZ: `Sp`). Total sales/revenue scaled "
        "by market equity (non-positive market equity yields NaN). JKP group: "
        "VALUE; direction: +1; in-sample period: 1979-1991; Barbee, Mukherji "
        "and Raines (1996)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return total revenue divided by market equity."""
    return safe_div(panel["fund:revenue"], panel["val:market_cap"], positive_denom=True)
