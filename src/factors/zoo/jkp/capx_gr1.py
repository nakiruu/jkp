"""JKP capx_gr1: CAPEX growth (1 year).

Reference:
    Xie, H. (2001). "The Mispricing of Abnormal Accruals." The Accounting
    Review, 76(3), 357-373.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_capx_gr1",
    "nickname": "CAPEX growth (1 year)",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{CAPX}_{t} - \mathrm{CAPX}_{t-252}}{\mathrm{CAPX}_{t-252}}",
    "columns_required": ["fund:capex"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `capx_gr1` (HXZ: `Ig`). Trailing 1-year (252 trading "
        "days) percentage growth in capital expenditure (non-positive lagged "
        "CAPEX yields NaN). JKP group: INVESTMENT; direction: -1; in-sample "
        "period: 1971-1992; Xie (2001)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage growth in capital expenditure."""
    return pct_change(panel["fund:capex"], 252, positive_denom=True)
