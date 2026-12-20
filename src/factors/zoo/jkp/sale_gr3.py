"""JKP sale_gr3: Sales Growth (3 years).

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
    "id": "jkp_sale_gr3",
    "nickname": "Sales Growth (3 years)",
    "theme": ["value", "growth"],
    "formula_latex": r"\frac{\mathrm{SALE}_{t} - \mathrm{SALE}_{t-756}}{\mathrm{SALE}_{t-756}}",
    "columns_required": ["fund:revenue"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 757,
    "notes": (
        "JKP characteristic `sale_gr3` (HXZ: `Sr`). Three-year (756 trading "
        "days) percentage growth in sales/revenue. JKP group: VALUE; "
        "direction: -1 (lower sales growth firms outperform); in-sample "
        "period: 1968-1989; Lakonishok, Shleifer and Vishny (1994)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 3-year (756-trading-day) percentage growth in revenue."""
    return pct_change(panel["fund:revenue"], 756)
