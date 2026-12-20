"""JKP niq_be_chg1: Change in quarterly return on equity.

Reference:
    Hou, K., Xue, C., & Zhang, L. (2020). "Replicating Anomalies." Review of
    Financial Studies, 33(5), 2019-2133.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_niq_be_chg1",
    "nickname": "Change in quarterly return on equity",
    "theme": ["quality", "growth"],
    "formula_latex": r"\mathrm{ROE}_{t} - \mathrm{ROE}_{t-252},\quad \mathrm{ROE}_{t} = \frac{\mathrm{NIQ}_{t}}{\mathrm{BE}_{t-63}}",
    "columns_required": ["fund:net_income_q", "fund:book_equity"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 316,
    "notes": (
        "JKP characteristic `niq_be_chg1` (HXZ: `dRoe`). 4-quarter (252-day) "
        "change in quarterly return on equity. JKP group: Profitability; "
        "direction: +1; in-sample period: 1967-2016; Hou, Xue and Zhang (2020)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 4-quarter change in quarterly return on equity."""
    roe = safe_div(
        panel["fund:net_income_q"],
        delay(panel["fund:book_equity"], 63),
        positive_denom=True,
    )
    return delta(roe, 252)
