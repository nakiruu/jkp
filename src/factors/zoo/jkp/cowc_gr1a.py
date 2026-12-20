"""JKP cowc_gr1a: Change in current operating working capital scaled by total assets.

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
    "id": "jkp_cowc_gr1a",
    "nickname": "Change in current operating working capital",
    "theme": ["growth", "quality"],
    "formula_latex": (
        r"\frac{\Delta_{252}\big((\mathrm{ACT}_{t} - \mathrm{CASH}_{t}) - "
        r"(\mathrm{LCT}_{t} - \mathrm{DLC}_{t})\big)}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:current_assets",
        "fund:cash",
        "fund:current_liabilities",
        "fund:short_term_debt",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `cowc_gr1a` (HXZ: `dWc`). Trailing 1-year (252 "
        "trading days) change in net noncash current operating working capital "
        "scaled by total assets. JKP group: INVESTMENT; direction: -1; in-sample "
        "period: 1962-2001; Richardson et al. (2005)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in current operating working capital scaled by total assets."""
    coa = as_clean_float(panel["fund:current_assets"]) - as_clean_float(panel["fund:cash"])
    col = as_clean_float(panel["fund:current_liabilities"]) - as_clean_float(
        panel["fund:short_term_debt"]
    )
    cowc = coa - col
    return safe_div(delta(cowc, 252), panel["fund:total_assets"], positive_denom=True)
