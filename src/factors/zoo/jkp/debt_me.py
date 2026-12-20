"""JKP debt_me: Debt-to-market.

Reference:
    Bhandari, L. C. (1988). "Debt/Equity Ratio and Expected Common Stock
    Returns: Empirical Evidence." Journal of Finance, 43(2), 507-528.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_debt_me",
    "nickname": "Debt-to-market",
    "theme": ["value", "leverage"],
    "formula_latex": r"\frac{\mathrm{DEBT}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:total_debt", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `debt_me` (HXZ: `Dm`). Total book debt scaled by "
        "market equity (non-positive market equity yields NaN). JKP group: "
        "VALUE; direction: +1; in-sample period: 1948-1979; Bhandari (1988)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return total debt divided by market equity."""
    return safe_div(panel["fund:total_debt"], panel["val:market_cap"], positive_denom=True)
