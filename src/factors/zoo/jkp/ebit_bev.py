"""JKP ebit_bev: Return on net operating assets (EBIT-to-lagged book enterprise value).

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
    "id": "jkp_ebit_bev",
    "nickname": "Return on net operating assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{EBIT}_{t}}{\mathrm{BEV}_{t-252}},\quad \mathrm{BEV} = \mathrm{BE} + \mathrm{DEBT} - \mathrm{CASH}",
    "columns_required": [
        "fund:ebit",
        "fund:book_equity",
        "fund:total_debt",
        "fund:cash",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ebit_bev` (HXZ: `Rna`). EBIT scaled by 1-year "
        "lagged book enterprise value (BE + Debt - Cash; non-positive lagged "
        "BEV yields NaN). JKP group: Profitability; direction: +1; in-sample "
        "period: 1984-2002; Soliman (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return EBIT divided by 1-year lagged book enterprise value."""
    bev = (
        as_clean_float(panel["fund:book_equity"])
        + as_clean_float(panel["fund:total_debt"])
        - as_clean_float(panel["fund:cash"])
    )
    return safe_div(panel["fund:ebit"], delay(bev, 252), positive_denom=True)
