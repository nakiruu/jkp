"""JKP ni_me: Earnings-to-price (Net income scaled by market equity).

Reference:
    Basu, S. (1983). "The Relationship Between Earnings' Yield, Market Value and
    Return for NYSE Common Stocks: Further Evidence." Journal of Financial
    Economics, 12(1), 129-156.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_ni_me",
    "nickname": "Earnings-to-price",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{NI}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:net_income", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `ni_me` (HXZ: `Ep`). Net income scaled by market "
        "equity (non-positive market equity yields NaN). JKP group: VALUE; "
        "direction: +1; in-sample period: 1963-1979; Basu (1983)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return net income divided by market equity."""
    return safe_div(panel["fund:net_income"], panel["val:market_cap"], positive_denom=True)
