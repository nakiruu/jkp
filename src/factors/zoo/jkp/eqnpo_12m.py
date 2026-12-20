"""JKP eqnpo_12m: Equity net payout (negative 12-month composite equity issuance).

Reference:
    Daniel, K., & Titman, S. (2006). "Market Reactions to Tangible and
    Intangible Information." Journal of Finance, 61(4), 1605-1643.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_eqnpo_12m",
    "nickname": "Equity net payout",
    "theme": ["value", "growth"],
    "formula_latex": (
        r"\ln\!\left(\frac{\mathrm{RI}_{t}}{\mathrm{RI}_{t-252}}\right)"
        r" - \ln\!\left(\frac{\mathrm{ME}_{t}}{\mathrm{ME}_{t-252}}\right)"
    ),
    "columns_required": ["close", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `eqnpo_12m` (HXZ: `Cei`). Trailing 12-month (252 "
        "trading days) log total return minus log market-cap growth (negative of "
        "Daniel-Titman composite equity issuance). JKP group: INVESTMENT; "
        "direction: +1; in-sample period: 1968-2003; Daniel and Titman (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 12-month equity net payout (log price return minus log market-cap growth)."""
    close = as_clean_float(panel["close"])
    me = as_clean_float(panel["val:market_cap"])
    ret_ratio = safe_div(close, delay(close, 252), positive_denom=True)
    me_ratio = safe_div(me, delay(me, 252), positive_denom=True)
    log_ret = np.log(ret_ratio.where(ret_ratio > 0))
    log_me_gr = np.log(me_ratio.where(me_ratio > 0))
    return as_clean_float(log_ret - log_me_gr)
