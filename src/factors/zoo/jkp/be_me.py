"""JKP be_me: Book-to-market equity.

Reference:
    Rosenberg, B., Reid, K., & Lanstein, R. (1985). "Persuasive Evidence of
    Market Inefficiency." Journal of Portfolio Management, 11(3), 9-16.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_be_me",
    "nickname": "Book-to-market equity",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{BE}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:book_equity", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `be_me` (HXZ: `Bm`). Book equity scaled by market "
        "equity (non-positive market equity yields NaN). JKP group: VALUE; "
        "direction: +1; in-sample period: 1973-1984; Rosenberg, Reid and "
        "Lanstein (1985)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return book equity divided by market equity."""
    return safe_div(panel["fund:book_equity"], panel["val:market_cap"], positive_denom=True)
