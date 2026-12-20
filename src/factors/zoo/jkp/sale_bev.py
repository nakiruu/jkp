"""JKP sale_bev: Asset turnover (Sales-to-lagged book enterprise value).

Reference:
    Soliman, M. T. (2008). "The Use of DuPont Analysis by Market Participants."
    The Accounting Review, 83(3), 823-853.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_sale_bev",
    "nickname": "Asset turnover",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{SALE}_{t}}{\mathrm{BEV}_{t-252}},\quad \mathrm{BEV} = \mathrm{BE} + \mathrm{DEBT} - \mathrm{CASH}",
    "columns_required": [
        "fund:sales",
        "fund:book_equity",
        "fund:total_debt",
        "fund:cash",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `sale_bev` (HXZ: `Ato`). Sales scaled by 1-year "
        "lagged book enterprise value (BE + Debt - Cash; non-positive lagged "
        "BEV yields NaN). JKP group: Profitability; direction: +1; in-sample "
        "period: 1984-2002; Soliman (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return sales divided by 1-year lagged book enterprise value."""
    bev = (
        as_clean_float(panel["fund:book_equity"])
        + as_clean_float(panel["fund:total_debt"])
        - as_clean_float(panel["fund:cash"])
    )
    return safe_div(panel["fund:sales"], delay(bev, 252), positive_denom=True)
