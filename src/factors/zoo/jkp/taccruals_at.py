"""JKP taccruals_at: Total accruals scaled by total assets.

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
    "id": "jkp_taccruals_at",
    "nickname": "Total accruals",
    "theme": ["quality"],
    "formula_latex": (
        r"\frac{\Delta_{252}(\mathrm{AT}_{t} - \mathrm{CASH}_{t} + "
        r"\mathrm{STI}_{t} - \mathrm{LT}_{t} - \mathrm{PSTK}_{t})}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:total_assets",
        "fund:cash",
        "fund:short_term_investments",
        "fund:total_liabilities",
        "fund:preferred_stock",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `taccruals_at` (HXZ: `Ta`). Richardson et al. (2005) "
        "total accruals (change in working capital + change in net noncurrent "
        "operating assets + change in net financial assets) scaled by total "
        "assets. JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1962-2001; Richardson et al. (2005)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year total accruals scaled by total assets."""
    at = as_clean_float(panel["fund:total_assets"])
    net_noncash = (
        at
        - as_clean_float(panel["fund:cash"])
        + as_clean_float(panel["fund:short_term_investments"])
        - as_clean_float(panel["fund:total_liabilities"])
        - as_clean_float(panel["fund:preferred_stock"])
    )
    return safe_div(delta(net_noncash, 252), at, positive_denom=True)
