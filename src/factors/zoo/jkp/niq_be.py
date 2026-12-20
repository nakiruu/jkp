"""JKP niq_be: Quarterly return on equity.

Reference:
    Hou, K., Xue, C., & Zhang, L. (2015). "Digesting Anomalies: An Investment
    Approach." Review of Financial Studies, 28(3), 650-705.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_niq_be",
    "nickname": "Quarterly return on equity",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{NIQ}_{t}}{\mathrm{BE}_{t-63}}",
    "columns_required": ["fund:net_income_q", "fund:book_equity"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 64,
    "notes": (
        "JKP characteristic `niq_be` (HXZ: `Roe`). Quarterly net income scaled "
        "by 1-quarter lagged book equity (non-positive lagged book equity "
        "yields NaN). JKP group: Profitability; direction: +1; in-sample "
        "period: 1972-2012; Hou, Xue and Zhang (2015)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return quarterly net income divided by 1-quarter lagged book equity."""
    be_lag = delay(panel["fund:book_equity"], 63)
    return safe_div(panel["fund:net_income_q"], be_lag, positive_denom=True)
