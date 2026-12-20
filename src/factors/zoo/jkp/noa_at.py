"""JKP noa_at: Net operating assets scaled by total assets.

Reference:
    Hirshleifer, D., Hou, K., Teoh, S. H., & Zhang, Y. (2004). "Do Investors
    Overvalue Firms with Bloated Balance Sheets?" Journal of Accounting and
    Economics, 38, 297-331.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_noa_at",
    "nickname": "Net operating assets",
    "theme": ["quality", "growth"],
    "formula_latex": (
        r"\frac{(\mathrm{AT}_{t} - \mathrm{CASH}_{t}) - "
        r"(\mathrm{AT}_{t} - \mathrm{DLC}_{t} - \mathrm{DLTT}_{t} - "
        r"\mathrm{MIB}_{t} - \mathrm{PSTK}_{t} - \mathrm{BE}_{t})}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:total_assets",
        "fund:cash",
        "fund:short_term_debt",
        "fund:long_term_debt",
        "fund:minority_interest",
        "fund:preferred_stock",
        "fund:book_equity",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `noa_at` (HXZ: `Noa`). Net operating assets (operating "
        "assets minus operating liabilities) scaled by total assets. JKP group: "
        "INVESTMENT; direction: -1; in-sample period: 1964-2002; Hirshleifer et "
        "al. (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return net operating assets divided by total assets."""
    at = as_clean_float(panel["fund:total_assets"])
    oa = at - as_clean_float(panel["fund:cash"])
    ol = (
        at
        - as_clean_float(panel["fund:short_term_debt"])
        - as_clean_float(panel["fund:long_term_debt"])
        - as_clean_float(panel["fund:minority_interest"])
        - as_clean_float(panel["fund:preferred_stock"])
        - as_clean_float(panel["fund:book_equity"])
    )
    noa = oa - ol
    return safe_div(noa, at, positive_denom=True)
