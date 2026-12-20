"""JKP nncoa_gr1a: Change in net noncurrent operating assets scaled by total assets.

Reference:
    Richardson, S. A., Sloan, R. G., Soliman, M. T., & Tuna, I. (2005).
    "Accrual Reliability, Earnings Persistence and Stock Prices." Journal of
    Accounting and Economics, 39(3), 437-485.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_nncoa_gr1a",
    "nickname": "Change in net noncurrent operating assets",
    "theme": ["growth", "quality"],
    "formula_latex": (
        r"\frac{\Delta_{252}\big((\mathrm{AT}_{t} - \mathrm{ACT}_{t} - \mathrm{IVAO}_{t}) - "
        r"(\mathrm{LT}_{t} - \mathrm{LCT}_{t} - \mathrm{DLTT}_{t})\big)}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:total_assets",
        "fund:current_assets",
        "fund:long_term_investments",
        "fund:total_liabilities",
        "fund:current_liabilities",
        "fund:long_term_debt",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `nncoa_gr1a` (HXZ: `dNco`). Trailing 1-year (252 "
        "trading days) change in net noncurrent operating assets (NCOA minus "
        "NCOL) scaled by total assets. JKP group: INVESTMENT; direction: -1; "
        "in-sample period: 1962-2001; Richardson et al. (2005)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in net noncurrent operating assets scaled by total assets."""
    at = as_clean_float(panel["fund:total_assets"])
    ncoa = (
        at
        - as_clean_float(panel["fund:current_assets"])
        - as_clean_float(panel["fund:long_term_investments"])
    )
    ncol = (
        as_clean_float(panel["fund:total_liabilities"])
        - as_clean_float(panel["fund:current_liabilities"])
        - as_clean_float(panel["fund:long_term_debt"])
    )
    nncoa = ncoa - ncol
    return safe_div(delta(nncoa, 252), at, positive_denom=True)
