"""JKP bev_mev: Book-to-market enterprise value.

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
    "id": "jkp_bev_mev",
    "nickname": "Book-to-market enterprise value",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{BE}_{t} + \mathrm{DEBT}_{t} - \mathrm{CASH}_{t}}{\mathrm{ME}_{t} + \mathrm{DEBT}_{t} - \mathrm{CASH}_{t}}",
    "columns_required": [
        "fund:book_equity",
        "fund:total_debt",
        "fund:cash",
        "val:market_cap",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `bev_mev` (HXZ: `Ebp`). Book enterprise value "
        "(BE + total debt - cash) scaled by market enterprise value "
        "(ME + total debt - cash; non-positive MEV yields NaN). JKP group: "
        "VALUE; direction: +1; in-sample period: 1962-2001; Penman, "
        "Richardson and Tuna (2007)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return book enterprise value divided by market enterprise value."""
    net_debt = as_clean_float(panel["fund:total_debt"]) - as_clean_float(panel["fund:cash"])
    bev = as_clean_float(panel["fund:book_equity"]) + net_debt
    mev = as_clean_float(panel["val:market_cap"]) + net_debt
    return safe_div(bev, mev, positive_denom=True)
