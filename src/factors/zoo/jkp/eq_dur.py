"""JKP eq_dur: Equity duration.

Reference:
    Dechow, P. M., Sloan, R. G., & Soliman, M. T. (2004). "Implied Equity
    Duration: A New Measure of Equity Risk." Review of Accounting Studies,
    9(2-3), 197-228.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, pct_change, safe_div

__alpha_meta__ = {
    "id": "jkp_eq_dur",
    "nickname": "Equity duration",
    "theme": ["value"],
    "formula_latex": (
        r"\frac{\sum_{t=1}^{T} t \cdot \frac{\mathrm{CD}_{t}}{(1+r)^{t}}}{\mathrm{ME}_{0}}"
        r" + \left(T + \frac{1+r}{r}\right)\left(1 - \frac{\sum_{t=1}^{T}"
        r" \frac{\mathrm{CD}_{t}}{(1+r)^{t}}}{\mathrm{ME}_{0}}\right)"
    ),
    "columns_required": [
        "fund:book_equity",
        "fund:net_income",
        "fund:revenue",
        "val:market_cap",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `eq_dur` (HXZ: `Dur`). Dechow, Sloan, and Soliman "
        "(2004) implied equity duration over a 10-year forecast horizon (r=12%, "
        "ROE AR(1)=0.57 reverting to 12%, sales growth AR(1)=0.24 reverting to "
        "6%). JKP group: VALUE; direction: -1 (shorter-duration value stocks "
        "outperform); in-sample period: 1962-1998; Dechow, Sloan and Soliman "
        "(2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return Dechow-Sloan-Soliman (2004) implied equity duration."""
    horizon = 10
    r = 0.12
    roe_mean = 0.12
    roe_ar = 0.57
    g_mean = 0.06
    g_ar = 0.24

    be = as_clean_float(panel["fund:book_equity"])
    ni = as_clean_float(panel["fund:net_income"])
    sale = as_clean_float(panel["fund:revenue"])
    me = as_clean_float(panel["val:market_cap"])

    be_t = be.where(be > 0)
    roe_t = safe_div(ni, delay(be, 252), positive_denom=True)
    g_t = pct_change(sale, 252)

    cd_pv_sum = pd.DataFrame(0.0, index=be.index, columns=be.columns, dtype=float)
    cd_weighted_pv_sum = pd.DataFrame(0.0, index=be.index, columns=be.columns, dtype=float)

    for t in range(1, horizon + 1):
        roe_t = roe_ar * roe_t + (1.0 - roe_ar) * roe_mean
        g_t = g_ar * g_t + (1.0 - g_ar) * g_mean
        cd_t = be_t * (roe_t - g_t)
        pv_t = cd_t / ((1.0 + r) ** t)
        cd_pv_sum = cd_pv_sum + pv_t
        cd_weighted_pv_sum = cd_weighted_pv_sum + t * pv_t
        be_t = be_t * (1.0 + g_t)

    pv_ratio = safe_div(cd_pv_sum, me, positive_denom=True)
    weighted_ratio = safe_div(cd_weighted_pv_sum, me, positive_denom=True)
    terminal_dur = horizon + (1.0 + r) / r
    return as_clean_float(weighted_ratio + terminal_dur * (1.0 - pv_ratio))
