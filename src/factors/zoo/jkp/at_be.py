"""JKP at_be: Book leverage (Total assets-to-book equity).

Reference:
    Fama, E. F., & French, K. R. (1992). "The Cross-Section of Expected Stock
    Returns." Journal of Finance, 47(2), 427-465.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_at_be",
    "nickname": "Book leverage",
    "theme": ["leverage", "quality"],
    "formula_latex": r"\frac{\mathrm{AT}_{t}}{\mathrm{BE}_{t}}",
    "columns_required": ["fund:total_assets", "fund:book_equity"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `at_be` (HXZ: `Bl`). Book assets divided by book "
        "equity (non-positive book equity yields NaN). JKP group: "
        "Profitability; direction: -1; in-sample period: 1963-1990; Fama and "
        "French (1992)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return total assets divided by book equity."""
    return safe_div(panel["fund:total_assets"], panel["fund:book_equity"], positive_denom=True)
