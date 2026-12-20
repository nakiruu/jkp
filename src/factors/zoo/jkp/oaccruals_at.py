"""JKP oaccruals_at: Operating accruals scaled by total assets.

Reference:
    Sloan, R. G. (1996). "Do Stock Prices Fully Reflect Information in Accruals
    and Cash Flows About Future Earnings?" The Accounting Review, 71(3),
    289-315.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_oaccruals_at",
    "nickname": "Operating accruals",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{NI}_{t} - \mathrm{OCF}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:net_income", "fund:operating_cash_flow", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `oaccruals_at` (HXZ: `Oa`). Operating accruals "
        "(net income minus operating cash flow) scaled by total assets. JKP "
        "group: INVESTMENT; direction: -1; in-sample period: 1962-1991; "
        "Sloan (1996)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating accruals (net income minus operating cash flow) scaled by total assets."""
    oacc = as_clean_float(panel["fund:net_income"]) - as_clean_float(
        panel["fund:operating_cash_flow"]
    )
    return safe_div(oacc, panel["fund:total_assets"], positive_denom=True)
