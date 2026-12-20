"""JKP cash_at: Cash-to-assets.

Reference:
    Palazzo, B. (2012). "Cash Holdings, Risk, and Expected Returns." Journal of
    Financial Economics, 104(1), 162-185.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_cash_at",
    "nickname": "Cash-to-assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{CASH}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:cash", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `cash_at` (HXZ: `Cta`). Cash and short-term "
        "investments scaled by total assets (non-positive assets yield NaN). "
        "JKP group: INTANGIBLES; direction: +1; in-sample period: 1972-2009; "
        "Palazzo (2012)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cash and short-term investments divided by total assets."""
    return safe_div(panel["fund:cash"], panel["fund:total_assets"], positive_denom=True)
