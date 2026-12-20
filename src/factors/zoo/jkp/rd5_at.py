"""JKP rd5_at: R&D capital-to-book assets.

Reference:
    Li, D. (2011). "Financial Constraints, R&D Investment, and Stock Returns."
    Review of Financial Studies, 24(9), 2974-3007.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_rd5_at",
    "nickname": "R&D capital-to-book assets",
    "theme": ["growth", "quality"],
    "formula_latex": r"\frac{\sum_{k=0}^{4}(1 - 0.2k)\,\mathrm{XRD}_{t-252k}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:rd_expense", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1009,
    "notes": (
        "JKP characteristic `rd5_at` (HXZ: `Rca`). Five-year linearly "
        "amortized R&D capital (20% annual depreciation) scaled by total "
        "assets (non-positive assets yield NaN). JKP group: INTANGIBLES; "
        "direction: +1; in-sample period: 1952-2004; Li (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 5-year amortized R&D capital divided by total assets."""
    rd = as_clean_float(panel["fund:rd_expense"])
    rd_cap = (
        rd
        + 0.8 * delay(rd, 252)
        + 0.6 * delay(rd, 504)
        + 0.4 * delay(rd, 756)
        + 0.2 * delay(rd, 1008)
    )
    return safe_div(rd_cap, panel["fund:total_assets"], positive_denom=True)
