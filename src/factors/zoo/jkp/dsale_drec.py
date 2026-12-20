"""JKP dsale_drec: Change sales minus change receivables.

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
    "id": "jkp_dsale_drec",
    "nickname": "Change sales minus change receivables",
    "theme": ["quality", "growth"],
    "formula_latex": r"\frac{\Delta \mathrm{SALE}_{t}}{\mathrm{SALE}_{t-252}} - \frac{\Delta \mathrm{RECT}_{t}}{\mathrm{RECT}_{t-252}}",
    "columns_required": ["fund:revenue", "fund:receivables"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `dsale_drec` (HXZ: `dSa`). Annual percentage change "
        "in sales minus annual percentage change in accounts receivable. "
        "JKP group: INTANGIBLES; direction: -1; in-sample period: 1974-1988; "
        "Abarbanell and Bushee (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage change in revenue minus 1-year percentage change in receivables."""
    dsale = pct_change(panel["fund:revenue"], 252, positive_denom=True)
    drec = pct_change(panel["fund:receivables"], 252, positive_denom=True)
    return as_clean_float(dsale - drec)
