"""JKP inv_gr1: Inventory growth (1 year).

Reference:
    Belo, F., & Lin, X. (2011). "The Inventory Growth Spread." Review of
    Financial Studies, 25(1), 278-313.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_inv_gr1",
    "nickname": "Inventory growth",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{INVT}_{t} - \mathrm{INVT}_{t-252}}{\mathrm{INVT}_{t-252}}",
    "columns_required": ["fund:inventory"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `inv_gr1` (HXZ: `Ivg`). Trailing 1-year (252 trading "
        "days) percentage growth in inventory (non-positive lagged inventory "
        "yields NaN). JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1965-2009; Belo and Lin (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage growth in inventory."""
    return pct_change(panel["fund:inventory"], 252, positive_denom=True)
