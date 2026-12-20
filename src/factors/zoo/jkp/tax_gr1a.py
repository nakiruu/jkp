"""JKP tax_gr1a: Tax expense surprise.

Reference:
    Thomas, J., & Zhang, F. X. (2011). "Tax Expense Momentum." Journal of
    Accounting Research, 49(3), 791-821.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_tax_gr1a",
    "nickname": "Tax expense surprise",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\mathrm{TXT}_{t} - \mathrm{TXT}_{t-252}}{\mathrm{AT}_{t-252}}",
    "columns_required": ["fund:tax_expense", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `tax_gr1a` (HXZ: `Tes`). Year-over-year change in "
        "tax expense scaled by lagged total assets. JKP group: Momentum; "
        "direction: +1; in-sample period: 1977-2006; Thomas and Zhang (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in tax expense scaled by lagged total assets."""
    return safe_div(
        delta(panel["fund:tax_expense"], 252),
        delay(panel["fund:total_assets"], 252),
        positive_denom=True,
    )
