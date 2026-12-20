"""JKP ppeinv_gr1a: Change in PPE and Inventory scaled by total assets.

Reference:
    Lyandres, E., Sun, L., & Zhang, L. (2008). "The New Issues Puzzle: Testing
    the Investment-Based Explanation." Review of Financial Studies, 21(6),
    2825-2855.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_ppeinv_gr1a",
    "nickname": "Change PPE and Inventory",
    "theme": ["growth"],
    "formula_latex": (
        r"\frac{\Delta_{252}\mathrm{PPEGT}_{t} + \Delta_{252}\mathrm{INVT}_{t}}"
        r"{\mathrm{AT}_{t}}"
    ),
    "columns_required": ["fund:ppe_gross", "fund:inventory", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ppeinv_gr1a` (HXZ: `dPia`). Trailing 1-year (252 "
        "trading days) change in gross property, plant, and equipment plus "
        "inventory, scaled by total assets. JKP group: INVESTMENT; direction: -1; "
        "in-sample period: 1970-2005; Lyandres, Sun and Zhang (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in gross PPE plus inventory scaled by total assets."""
    ppe_inv = as_clean_float(panel["fund:ppe_gross"]) + as_clean_float(panel["fund:inventory"])
    return safe_div(delta(ppe_inv, 252), panel["fund:total_assets"], positive_denom=True)
