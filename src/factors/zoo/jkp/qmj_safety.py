"""JKP qmj_safety: Quality minus Junk: Safety.

Reference:
    Asness, C. S., Frazzini, A., & Pedersen, L. H. (2019). "Quality Minus
    Junk." Review of Accounting Studies, 24(1), 34-112.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import (
    as_clean_float,
    delay,
    rank,
    safe_div,
    simple_ret,
    ts_beta,
    ts_std,
    zscore,
)

__alpha_meta__ = {
    "id": "jkp_qmj_safety",
    "nickname": "Quality minus Junk: Safety",
    "theme": ["quality", "leverage"],
    "formula_latex": r"z\!\left(\frac{1}{5}\sum_{k \in \{\mathrm{-}\beta,\,\mathrm{-LEV},\,\mathrm{-O},\,\mathrm{Z},\,\mathrm{-EVOL}\}} z(\mathrm{rank}(c_{k,t}))\right)",
    "columns_required": [
        "close",
        "mkt:ret",
        "val:market_cap",
        "fund:total_assets",
        "fund:total_liabilities",
        "fund:current_assets",
        "fund:current_liabilities",
        "fund:retained_earnings",
        "fund:ebit",
        "fund:sales",
        "fund:net_income",
        "fund:operating_cash_flow",
        "fund:book_equity",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `qmj_safety` (HXZ: N/A). Asness, Frazzini and "
        "Pedersen (2018/2019) QMJ safety pillar combining rank z-scores of low "
        "market beta, low leverage, low Ohlson O-score, high Altman Z-score, "
        "and low ROE volatility. JKP group: NEW; direction: +1; in-sample "
        "period: 1957-2016; Asness, Frazzini and Pedersen (2018)."
    ),
}


def _mean_available(dfs: list[pd.DataFrame]) -> pd.DataFrame:
    """Element-wise mean across available (non-NaN) component panels."""
    total = pd.DataFrame(0.0, index=dfs[0].index, columns=dfs[0].columns)
    count = pd.DataFrame(0.0, index=dfs[0].index, columns=dfs[0].columns)
    for df in dfs:
        clean = as_clean_float(df)
        valid = clean.notna()
        total = total + clean.where(valid, 0.0)
        count = count + valid.astype(np.float64)
    return safe_div(total, count, positive_denom=True)


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return QMJ safety pillar z-score."""
    close = as_clean_float(panel["close"])
    mkt_ret = as_clean_float(panel["mkt:ret"])
    me = as_clean_float(panel["val:market_cap"])
    at = as_clean_float(panel["fund:total_assets"])
    tl = as_clean_float(panel["fund:total_liabilities"])
    ca = as_clean_float(panel["fund:current_assets"])
    cl = as_clean_float(panel["fund:current_liabilities"])
    re = as_clean_float(panel["fund:retained_earnings"])
    ebit = as_clean_float(panel["fund:ebit"])
    sale = as_clean_float(panel["fund:sales"])
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])
    be = as_clean_float(panel["fund:book_equity"])

    # 1. Low beta
    ret = simple_ret(close, periods=1)
    bab = -ts_beta(ret, mkt_ret, window=252, min_periods=60)

    # 2. Low leverage
    lev = -safe_div(tl, at, positive_denom=True)

    # 3. Low Ohlson O-score
    wc = ca - cl
    ni_l1 = delay(ni, 252)
    o_score = (
        -1.32
        - 0.407 * as_clean_float(np.log(at.where(at > 0.0)))
        + 6.03 * safe_div(tl, at, positive_denom=True)
        - 1.43 * safe_div(wc, at, positive_denom=True)
        + 0.0757 * safe_div(cl, ca, positive_denom=True)
        - 1.72 * (tl > at).astype(np.float64).where(tl.notna() & at.notna())
        - 2.37 * safe_div(ni, at, positive_denom=True)
        - 1.83 * safe_div(ocf, tl, positive_denom=True)
        + 0.285 * ((ni < 0.0) & (ni_l1 < 0.0)).astype(np.float64).where(ni.notna() & ni_l1.notna())
        - 0.521 * safe_div(ni - ni_l1, ni.abs() + ni_l1.abs(), positive_denom=True)
    )

    # 4. High Altman Z-score
    z_altman = (
        1.2 * safe_div(wc, at, positive_denom=True)
        + 1.4 * safe_div(re, at, positive_denom=True)
        + 3.3 * safe_div(ebit, at, positive_denom=True)
        + 0.6 * safe_div(me, tl, positive_denom=True)
        + 1.0 * safe_div(sale, at, positive_denom=True)
    )

    # 5. Low ROE volatility
    roe = safe_div(ni, be, positive_denom=True)
    evol = -ts_std(roe, window=1260, min_periods=252)

    z_components = [
        zscore(rank(bab)),
        zscore(rank(lev)),
        zscore(rank(-as_clean_float(o_score))),
        zscore(rank(as_clean_float(z_altman))),
        zscore(rank(evol)),
    ]
    return zscore(_mean_available(z_components))
