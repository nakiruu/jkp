"""JKP gp_atl1: Gross profits-to-lagged assets.

Reference:
    Novy-Marx, R. (2013). "The Other Side of Value: The Gross Profitability
    Premium." Journal of Financial Economics, 108(1), 1-28.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_gp_atl1",
    "nickname": "Gross profits-to-lagged assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{GP}_{t}}{\mathrm{AT}_{t-252}}",
    "columns_required": ["fund:gross_profit", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `gp_atl1` (HXZ: `Gla`). Gross profit scaled by "
        "1-year lagged total assets (non-positive lagged assets yield NaN). "
        "JKP group: Profitability; direction: +1; in-sample period: 1967-2016; "
        "lagged-denominator variant of Novy-Marx (2013)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return gross profit divided by 1-year lagged total assets."""
    return safe_div(
        panel["fund:gross_profit"],
        delay(panel["fund:total_assets"], 252),
        positive_denom=True,
    )
