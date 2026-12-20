"""JKP qmj: Quality minus Junk: Composite.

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
    scaled_change,
    simple_ret,
    ts_beta,
    ts_std,
    zscore,
)

__alpha_meta__ = {
    "id": "jkp_qmj",
    "nickname": "Quality minus Junk: Composite",
    "theme": ["quality"],
    "formula_latex": r"\mathrm{QMJ}_{t} = z\!\left(\frac{\mathrm{Profitability}_{t} + \mathrm{Growth}_{t} + \mathrm{Safety}_{t}}{3}\right)",
    "columns_required": [
        "close",
        "mkt:ret",
        "val:market_cap",
        "fund:gross_profit",
        "fund:net_income",
        "fund:operating_cash_flow",
        "fund:total_assets",
        "fund:book_equity",
        "fund:sales",
        "fund:total_liabilities",
        "fund:current_assets",
        "fund:current_liabilities",
        "fund:retained_earnings",
        "fund:ebit",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `qmj` (HXZ: N/A). Asness, Frazzini and Pedersen "
        "(2018/2019) composite Quality-Minus-Junk score combining the "
        "Profitability, Growth, and Safety pillar z-scores. JKP group: NEW; "
        "direction: +1; in-sample period: 1957-2016; Asness, Frazzini and "
        "Pedersen (2018)."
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
    """Return composite QMJ score combining Profitability, Growth, and Safety."""
    close = as_clean_float(panel["close"])
    mkt_ret = as_clean_float(panel["mkt:ret"])
    me = as_clean_float(panel["val:market_cap"])
    gp = as_clean_float(panel["fund:gross_profit"])
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])
    at = as_clean_float(panel["fund:total_assets"])
    be = as_clean_float(panel["fund:book_equity"])
    sale = as_clean_float(panel["fund:sales"])
    tl = as_clean_float(panel["fund:total_liabilities"])
    ca = as_clean_float(panel["fund:current_assets"])
    cl = as_clean_float(panel["fund:current_liabilities"])
    re = as_clean_float(panel["fund:retained_earnings"])
    ebit = as_clean_float(panel["fund:ebit"])

    # Profitability pillar
    roe = safe_div(ni, be, positive_denom=True)
    prof = zscore(
        _mean_available(
            [
                zscore(rank(safe_div(gp, at, positive_denom=True))),
                zscore(rank(roe)),
                zscore(rank(safe_div(ni, at, positive_denom=True))),
                zscore(rank(safe_div(ocf, at, positive_denom=True))),
                zscore(rank(safe_div(gp, sale, positive_denom=True))),
                zscore(rank(-safe_div(ni - ocf, at, positive_denom=True))),
            ]
        )
    )

    # Growth pillar (5-year scaled changes)
    growth = zscore(
        _mean_available(
            [
                zscore(rank(scaled_change(gp, at, 1260, positive_denom=True))),
                zscore(rank(scaled_change(ni, be, 1260, positive_denom=True))),
                zscore(rank(scaled_change(ni, at, 1260, positive_denom=True))),
                zscore(rank(scaled_change(ocf, at, 1260, positive_denom=True))),
                zscore(rank(scaled_change(gp, sale, 1260, positive_denom=True))),
            ]
        )
    )

    # Safety pillar
    ret = simple_ret(close, periods=1)
    bab = -ts_beta(ret, mkt_ret, window=252, min_periods=60)
    lev = -safe_div(tl, at, positive_denom=True)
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
    z_altman = (
        1.2 * safe_div(wc, at, positive_denom=True)
        + 1.4 * safe_div(re, at, positive_denom=True)
        + 3.3 * safe_div(ebit, at, positive_denom=True)
        + 0.6 * safe_div(me, tl, positive_denom=True)
        + 1.0 * safe_div(sale, at, positive_denom=True)
    )
    evol = -ts_std(roe, window=1260, min_periods=252)
    safety = zscore(
        _mean_available(
            [
                zscore(rank(bab)),
                zscore(rank(lev)),
                zscore(rank(-as_clean_float(o_score))),
                zscore(rank(as_clean_float(z_altman))),
                zscore(rank(evol)),
            ]
        )
    )

    return zscore(_mean_available([prof, growth, safety]))
