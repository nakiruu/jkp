"""JKP fcf_me: Free cash flow-to-price.

Reference:
    Lakonishok, J., Shleifer, A., & Vishny, R. W. (1994). "Contrarian
    Investment, Extrapolation, and Risk." Journal of Finance, 49(5), 1541-1578.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_fcf_me",
    "nickname": "Free cash flow-to-price",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{FCF}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:free_cash_flow", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `fcf_me` (HXZ: `Cp`). Free cash flow scaled by "
        "market equity (non-positive market equity yields NaN). JKP group: "
        "VALUE; direction: +1; in-sample period: 1963-1990; Lakonishok, "
        "Shleifer and Vishny (1994)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return free cash flow divided by market equity."""
    return safe_div(panel["fund:free_cash_flow"], panel["val:market_cap"], positive_denom=True)
