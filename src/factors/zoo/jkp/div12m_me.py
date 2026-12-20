"""JKP div12m_me: Dividend yield.

Reference:
    Litzenberger, R. H., & Ramaswamy, K. (1979). "The Effect of Personal Taxes
    and Dividends on Capital Asset Prices: Theory and Empirical Evidence."
    Journal of Financial Economics, 7(2), 163-195.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_div12m_me",
    "nickname": "Dividend yield",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{DIV}^{12\mathrm{m}}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:dividends_12m", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `div12m_me` (HXZ: `Dp`). Trailing 12-month cash "
        "dividends scaled by market equity (non-positive market equity yields "
        "NaN). JKP group: VALUE; direction: +1; in-sample period: 1940-1980; "
        "Litzenberger and Ramaswamy (1979)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return trailing 12-month dividends divided by market equity."""
    return safe_div(panel["fund:dividends_12m"], panel["val:market_cap"], positive_denom=True)
