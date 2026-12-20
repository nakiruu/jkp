"""JKP dgp_dsale: Change gross margin minus change sales.

Reference:
    Abarbanell, J. S., & Bushee, B. J. (1998). "Abnormal Returns to a
    Fundamental Analysis Strategy." Accounting Review, 73(1), 19-45.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, pct_change

__alpha_meta__ = {
    "id": "jkp_dgp_dsale",
    "nickname": "Change gross margin minus change sales",
    "theme": ["quality", "growth"],
    "formula_latex": r"\frac{\Delta \mathrm{GP}_{t}}{\mathrm{GP}_{t-252}} - \frac{\Delta \mathrm{SALE}_{t}}{\mathrm{SALE}_{t-252}}",
    "columns_required": ["fund:gross_profit", "fund:revenue"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `dgp_dsale` (HXZ: `dGs`). Annual percentage change "
        "in gross profit minus annual percentage change in sales. JKP group: "
        "INTANGIBLES; direction: +1; in-sample period: 1974-1988; "
        "Abarbanell and Bushee (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage change in gross profit minus 1-year percentage change in sales."""
    dgp = pct_change(panel["fund:gross_profit"], 252, positive_denom=True)
    dsale = pct_change(panel["fund:revenue"], 252, positive_denom=True)
    return as_clean_float(dgp - dsale)
