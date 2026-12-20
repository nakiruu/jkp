"""JKP kz_index: Kaplan-Zingales index.

Reference:
    Lamont, O., Polk, C., & Saa-Requejo, J. (2001). "Financial Constraints and
    Stock Returns." Review of Financial Studies, 14(2), 529-554.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_kz_index",
    "nickname": "Kaplan-Zingales index",
    "theme": ["leverage", "quality"],
    "formula_latex": (
        r"-1.001909\frac{\mathrm{NI}_{t}+\mathrm{DP}_{t}}{\mathrm{PPENT}_{t-252}}"
        r"+0.2826389\frac{\mathrm{AT}_{t}+\mathrm{ME}_{t}-\mathrm{BE}_{t}}{\mathrm{AT}_{t}}"
        r"+3.139193\frac{\mathrm{DEBT}_{t}}{\mathrm{DEBT}_{t}+\mathrm{BE}_{t}}"
        r"-39.3678\frac{\mathrm{DIV}_{t}}{\mathrm{PPENT}_{t-252}}"
        r"-1.314759\frac{\mathrm{CASH}_{t}}{\mathrm{PPENT}_{t-252}}"
    ),
    "columns_required": [
        "fund:net_income",
        "fund:depreciation",
        "fund:ppe_net",
        "fund:total_assets",
        "fund:book_equity",
        "fund:total_debt",
        "fund:dividends",
        "fund:cash",
        "val:market_cap",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `kz_index` (HXZ: `Kz`). Kaplan-Zingales (1997) "
        "index of financing constraints following Lamont, Polk and Saa-Requejo "
        "(2001). JKP group: INTANGIBLES; direction: +1; in-sample period: "
        "1968-1995; Lamont, Polk and Saa-Requejo (2001)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return Kaplan-Zingales financing constraints index."""
    cf = as_clean_float(panel["fund:net_income"]) + as_clean_float(panel["fund:depreciation"])
    k_lag = delay(panel["fund:ppe_net"], 252)
    at = as_clean_float(panel["fund:total_assets"])
    be = as_clean_float(panel["fund:book_equity"])
    me = as_clean_float(panel["val:market_cap"])
    debt = as_clean_float(panel["fund:total_debt"])
    div = as_clean_float(panel["fund:dividends"])
    cash = as_clean_float(panel["fund:cash"])

    cf_k = safe_div(cf, k_lag, positive_denom=True)
    tobin_q = safe_div(at + me - be, at, positive_denom=True)
    lev = safe_div(debt, debt + be, positive_denom=True)
    div_k = safe_div(div, k_lag, positive_denom=True)
    cash_k = safe_div(cash, k_lag, positive_denom=True)

    kz = (
        -1.001909 * cf_k
        + 0.2826389 * tobin_q
        + 3.139193 * lev
        - 39.3678 * div_k
        - 1.314759 * cash_k
    )
    return as_clean_float(kz)
