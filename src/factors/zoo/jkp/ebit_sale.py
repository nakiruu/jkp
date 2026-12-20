"""JKP ebit_sale: Profit margin (EBIT-to-sales).

Reference:
    Soliman, M. T. (2008). "The Use of DuPont Analysis by Market Participants."
    The Accounting Review, 83(3), 823-853.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_ebit_sale",
    "nickname": "Profit margin",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{EBIT}_{t}}{\mathrm{SALE}_{t}}",
    "columns_required": ["fund:ebit", "fund:sales"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `ebit_sale` (HXZ: `Pm`). Operating income (EBIT) "
        "scaled by sales (non-positive sales yield NaN). JKP group: "
        "Profitability; direction: +1; in-sample period: 1984-2002; Soliman (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return EBIT divided by sales."""
    return safe_div(panel["fund:ebit"], panel["fund:sales"], positive_denom=True)
