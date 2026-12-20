"""JKP at_turnover: Capital turnover (Sales-to-lagged total assets).

Reference:
    Haugen, R. A., & Baker, N. L. (1996). "Commonality in the Determinants of
    Expected Stock Returns." Journal of Financial Economics, 41(3), 401-439.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_at_turnover",
    "nickname": "Capital turnover",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{SALE}_{t}}{\mathrm{AT}_{t-252}}",
    "columns_required": ["fund:sales", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `at_turnover` (HXZ: `Cto`). Sales scaled by 1-year "
        "lagged total assets (non-positive lagged assets yield NaN). JKP group: "
        "Profitability; direction: +1; in-sample period: 1979-1993; Haugen and "
        "Baker (1996)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return sales divided by 1-year lagged total assets."""
    return safe_div(panel["fund:sales"], delay(panel["fund:total_assets"], 252), positive_denom=True)
