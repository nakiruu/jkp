"""JKP ocf_me: Operating cash flow-to-market.

Reference:
    Desai, H., Rajgopal, S., & Venkatachalam, M. (2004). "Value-Glamour and
    Accruals Mispricing: One Anomaly or Two?" Accounting Review, 79(2),
    355-385.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_ocf_me",
    "nickname": "Operating cash flow-to-market",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{OCF}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:operating_cash_flow", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `ocf_me` (HXZ: `Ocp`). Operating cash flow scaled "
        "by market equity (non-positive market equity yields NaN). JKP group: "
        "VALUE; direction: +1; in-sample period: 1973-1997; Desai, Rajgopal "
        "and Venkatachalam (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating cash flow divided by market equity."""
    return safe_div(panel["fund:operating_cash_flow"], panel["val:market_cap"], positive_denom=True)
