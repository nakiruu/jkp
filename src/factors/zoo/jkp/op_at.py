"""JKP op_at: Operating profits-to-book assets.

Reference:
    Ball, R., Gerakos, J., Linnainmaa, J. T., & Nikolaev, V. (2015).
    "Deflating Profitability." Journal of Financial Economics, 117(2), 225-248.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_op_at",
    "nickname": "Operating profits-to-book assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{OP}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:operating_profit", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `op_at` (HXZ: `Opa`). Operating profit scaled by "
        "total assets (non-positive assets yield NaN). JKP group: "
        "Profitability; direction: +1; in-sample period: 1963-2013; Ball et al. (2015)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating profit divided by total assets."""
    return safe_div(panel["fund:operating_profit"], panel["fund:total_assets"], positive_denom=True)
