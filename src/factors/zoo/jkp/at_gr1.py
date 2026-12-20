"""JKP at_gr1: Asset Growth (1-year total assets growth).

Reference:
    Cooper, M. J., Gulen, H., & Schill, M. J. (2008). "Asset Growth and the
    Cross-Section of Stock Returns." Journal of Finance, 63(4), 1609-1651.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_at_gr1",
    "nickname": "Asset Growth",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{AT}_{t} - \mathrm{AT}_{t-252}}{\mathrm{AT}_{t-252}}",
    "columns_required": ["fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `at_gr1` (HXZ: `I/A`). Trailing 1-year (252 trading "
        "days) percentage growth in total book assets (non-positive lagged assets "
        "yield NaN). JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1968-2003; Cooper, Gulen and Schill (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage change in total assets."""
    return pct_change(panel["fund:total_assets"], 252, positive_denom=True)
