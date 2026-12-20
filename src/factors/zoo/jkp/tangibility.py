"""JKP tangibility: Asset tangibility.

Reference:
    Hahn, J., & Lee, H. (2009). "Financial Constraints, Debt Capacity, and the
    Cross-Section of Stock Returns." Journal of Finance, 64(2), 891-921.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_tangibility",
    "nickname": "Asset tangibility",
    "theme": ["quality", "leverage"],
    "formula_latex": r"\frac{\mathrm{CASH}_{t} + 0.715\,\mathrm{RECT}_{t} + 0.547\,\mathrm{INVT}_{t} + 0.535\,\mathrm{PPENT}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": [
        "fund:cash",
        "fund:receivables",
        "fund:inventory",
        "fund:ppe_net",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `tangibility` (HXZ: `Tan`). Berger-Ofek-Swary "
        "liquidation-weighted asset tangibility scaled by total assets "
        "(non-positive assets yield NaN). JKP group: INTANGIBLES; "
        "direction: +1; in-sample period: 1973-2001; Hahn and Lee (2009)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return liquidation-weighted tangible assets divided by total assets."""
    tangible = (
        as_clean_float(panel["fund:cash"])
        + 0.715 * as_clean_float(panel["fund:receivables"])
        + 0.547 * as_clean_float(panel["fund:inventory"])
        + 0.535 * as_clean_float(panel["fund:ppe_net"])
    )
    return safe_div(tangible, panel["fund:total_assets"], positive_denom=True)
