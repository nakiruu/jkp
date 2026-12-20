"""JKP lnoa_gr1a: Change in long-term net operating assets scaled by total assets.

Reference:
    Fairfield, P. M., Whisenant, J. S., & Yohn, T. L. (2003). "Accrued Earnings
    and Growth: Implications for Future Profitability and Market Mispricing."
    The Accounting Review, 78(1), 353-371.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_lnoa_gr1a",
    "nickname": "Change in long-term net operating assets",
    "theme": ["growth"],
    "formula_latex": (
        r"\frac{\Delta_{252}(\mathrm{PPENT}_{t} + \mathrm{INTAN}_{t} + "
        r"\mathrm{AO}_{t} - \mathrm{LO}_{t}) + \mathrm{DP}_{t}}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:ppe_net",
        "fund:intangibles",
        "fund:other_assets",
        "fund:other_liabilities",
        "fund:depreciation",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `lnoa_gr1a` (HXZ: `dLno`). Trailing 1-year (252 "
        "trading days) change in long-term net operating assets (net PPE + "
        "intangibles + other assets - other liabilities) plus depreciation, "
        "scaled by total assets. JKP group: INVESTMENT; direction: -1; in-sample "
        "period: 1964-1993; Fairfield, Whisenant and Yohn (2003)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in long-term net operating assets plus depreciation, scaled by assets."""
    lnoa = (
        as_clean_float(panel["fund:ppe_net"])
        + as_clean_float(panel["fund:intangibles"])
        + as_clean_float(panel["fund:other_assets"])
        - as_clean_float(panel["fund:other_liabilities"])
    )
    num = delta(lnoa, 252) + as_clean_float(panel["fund:depreciation"])
    return safe_div(num, panel["fund:total_assets"], positive_denom=True)
