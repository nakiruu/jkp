"""JKP inv_gr1a: Inventory change scaled by total assets.

Reference:
    Thomas, J. K., & Zhang, H. (2002). "Inventory Changes and Future Returns."
    Review of Accounting Studies, 7(2-3), 163-187.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div

__alpha_meta__ = {
    "id": "jkp_inv_gr1a",
    "nickname": "Inventory change",
    "theme": ["growth"],
    "formula_latex": r"\frac{\Delta_{252}\mathrm{INVT}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:inventory", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `inv_gr1a` (HXZ: `Ivc`). Trailing 1-year (252 trading "
        "days) change in inventory scaled by total assets. JKP group: INVESTMENT; "
        "direction: -1; in-sample period: 1970-1997; Thomas and Zhang (2002)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in inventory scaled by total assets."""
    return safe_div(
        delta(panel["fund:inventory"], 252),
        panel["fund:total_assets"],
        positive_denom=True,
    )
