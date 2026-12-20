"""JKP fnl_gr1a: Change in financial liabilities scaled by total assets.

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
    "id": "jkp_fnl_gr1a",
    "nickname": "Change in financial liabilities",
    "theme": ["leverage", "growth"],
    "formula_latex": (
        r"\frac{\Delta_{252}(\mathrm{DLTT}_{t} + \mathrm{DLC}_{t} + "
        r"\mathrm{PSTK}_{t})}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:long_term_debt",
        "fund:short_term_debt",
        "fund:preferred_stock",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `fnl_gr1a` (HXZ: `dFnl`). Trailing 1-year (252 "
        "trading days) change in financial liabilities (long-term debt + "
        "short-term debt + preferred stock) scaled by total assets. JKP group: "
        "INVESTMENT; direction: -1; in-sample period: 1962-2001; Richardson et "
        "al. (2005)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in financial liabilities scaled by total assets."""
    fnl = (
        as_clean_float(panel["fund:long_term_debt"])
        + as_clean_float(panel["fund:short_term_debt"])
        + as_clean_float(panel["fund:preferred_stock"])
    )
    return safe_div(delta(fnl, 252), panel["fund:total_assets"], positive_denom=True)
