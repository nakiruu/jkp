"""JKP gp_at: Gross profits-to-assets.

Reference:
    Novy-Marx, R. (2013). "The Other Side of Value: The Gross Profitability
    Premium." Journal of Financial Economics, 108(1), 1-28.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_gp_at",
    "nickname": "Gross profits-to-assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{GP}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:gross_profit", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `gp_at` (HXZ: `Gpa`). Gross profit scaled by total "
        "assets (non-positive assets yield NaN). JKP group: Profitability; "
        "direction: +1; in-sample period: 1963-2010; Novy-Marx (2013)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return gross profit divided by total assets."""
    return safe_div(panel["fund:gross_profit"], panel["fund:total_assets"], positive_denom=True)
