"""JKP netdebt_me: Net debt-to-price.

Reference:
    Penman, S. H., Richardson, S. A., & Tuna, I. (2007). "The Book-to-Price
    Effect in Stock Returns: Accounting for Leverage." Journal of Accounting
    Research, 45(2), 427-467.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_netdebt_me",
    "nickname": "Net debt-to-price",
    "theme": ["value", "leverage"],
    "formula_latex": r"\frac{\mathrm{DEBT}_{t} - \mathrm{CASH}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:total_debt", "fund:cash", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `netdebt_me` (HXZ: `Ndp`). Net debt (total debt "
        "minus cash and short-term investments) scaled by market equity "
        "(non-positive market equity yields NaN). JKP group: VALUE; "
        "direction: -1; in-sample period: 1962-2001; Penman, Richardson and "
        "Tuna (2007)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return net debt divided by market equity."""
    net_debt = as_clean_float(panel["fund:total_debt"]) - as_clean_float(panel["fund:cash"])
    return safe_div(net_debt, panel["val:market_cap"], positive_denom=True)
