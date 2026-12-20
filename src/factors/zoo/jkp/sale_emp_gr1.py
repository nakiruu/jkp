"""JKP sale_emp_gr1: Labor force efficiency.

Reference:
    Abarbanell, J. S., & Bushee, B. J. (1998). "Abnormal Returns to a
    Fundamental Analysis Strategy." Accounting Review, 73(1), 19-45.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change, safe_div

__alpha_meta__ = {
    "id": "jkp_sale_emp_gr1",
    "nickname": "Labor force efficiency",
    "theme": ["quality", "growth"],
    "formula_latex": r"\frac{\mathrm{SALE}_{t}/\mathrm{EMP}_{t}}{\mathrm{SALE}_{t-252}/\mathrm{EMP}_{t-252}} - 1",
    "columns_required": ["fund:revenue", "fund:employees"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `sale_emp_gr1` (HXZ: `Lfe`). Annual percentage "
        "change in sales per employee (non-positive employees or lagged "
        "sales-per-employee yield NaN). JKP group: INTANGIBLES; direction: +1; "
        "in-sample period: 1974-1988; Abarbanell and Bushee (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage change in revenue per employee."""
    sale_per_emp = safe_div(panel["fund:revenue"], panel["fund:employees"], positive_denom=True)
    return pct_change(sale_per_emp, 252, positive_denom=True)
