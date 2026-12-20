"""JKP ncol_gr1a: Change in noncurrent operating liabilities scaled by total assets.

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
    "id": "jkp_ncol_gr1a",
    "nickname": "Change in noncurrent operating liabilities",
    "theme": ["growth", "quality"],
    "formula_latex": (
        r"\frac{\Delta_{252}(\mathrm{LT}_{t} - \mathrm{LCT}_{t} - \mathrm{DLTT}_{t})"
        r"}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:total_liabilities",
        "fund:current_liabilities",
        "fund:long_term_debt",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ncol_gr1a` (HXZ: `dNcl`). Trailing 1-year (252 "
        "trading days) change in noncurrent operating liabilities (total "
        "liabilities minus current liabilities minus long-term debt) scaled by "
        "total assets. JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1962-2001; Richardson et al. (2005)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in noncurrent operating liabilities scaled by total assets."""
    ncol = (
        as_clean_float(panel["fund:total_liabilities"])
        - as_clean_float(panel["fund:current_liabilities"])
        - as_clean_float(panel["fund:long_term_debt"])
    )
    return safe_div(delta(ncol, 252), panel["fund:total_assets"], positive_denom=True)
