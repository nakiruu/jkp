"""JKP niq_at: Quarterly return on assets.

Reference:
    Balakrishnan, K., Bartov, E., & Faurel, L. (2010). "Post Loss/Profit
    Announcement Drift." Journal of Accounting and Economics, 50(1), 20-41.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_niq_at",
    "nickname": "Quarterly return on assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{NIQ}_{t}}{\mathrm{AT}_{t-63}}",
    "columns_required": ["fund:net_income_q", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 64,
    "notes": (
        "JKP characteristic `niq_at` (HXZ: `Roa`). Quarterly net income scaled "
        "by 1-quarter lagged total assets (non-positive lagged assets yield "
        "NaN). JKP group: Profitability; direction: +1; in-sample period: "
        "1976-2005; Balakrishnan, Bartov and Faurel (2010)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return quarterly net income divided by 1-quarter lagged total assets."""
    at_lag = delay(panel["fund:total_assets"], 63)
    return safe_div(panel["fund:net_income_q"], at_lag, positive_denom=True)
