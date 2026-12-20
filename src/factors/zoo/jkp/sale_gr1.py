"""JKP sale_gr1: Sales Growth (1 year).

Reference:
    Lakonishok, J., Shleifer, A., & Vishny, R. W. (1994). "Contrarian
    Investment, Extrapolation, and Risk." Journal of Finance, 49(5), 1541-1578.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_sale_gr1",
    "nickname": "Sales Growth (1 year)",
    "theme": ["value", "growth"],
    "formula_latex": r"\frac{\mathrm{SALE}_{t} - \mathrm{SALE}_{t-252}}{\mathrm{SALE}_{t-252}}",
    "columns_required": ["fund:revenue"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `sale_gr1` (HXZ: `Sg`). One-year (252 trading "
        "days) percentage growth in sales/revenue. JKP group: VALUE; "
        "direction: -1 (lower sales growth firms outperform); in-sample "
        "period: 1968-1989; Lakonishok, Shleifer and Vishny (1994)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year (252-trading-day) percentage growth in revenue."""
    return pct_change(panel["fund:revenue"], 252)
