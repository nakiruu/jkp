"""JKP mispricing_perf: Mispricing factor: Performance.

Reference:
    Stambaugh, R. F., & Yuan, Y. (2017). "Mispricing Factors." Review of
    Financial Studies, 30(4), 1270-1315.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, rank, safe_div

__alpha_meta__ = {
    "id": "jkp_mispricing_perf",
    "nickname": "Mispricing factor: Performance",
    "theme": ["quality", "momentum"],
    "formula_latex": r"\frac{1}{K}\sum_{k \in \{\mathrm{-O},\,\mathrm{MOM}_{12,1},\,\mathrm{GP/AT},\,\mathrm{ROA}_{q}\}} \mathrm{rank}(c_{k,t})",
    "columns_required": [
        "close",
        "fund:gross_profit",
        "fund:net_income_q",
        "fund:total_assets",
        "fund:total_liabilities",
        "fund:current_assets",
        "fund:current_liabilities",
        "fund:net_income",
        "fund:operating_cash_flow",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `mispricing_perf` (HXZ: N/A). Stambaugh and Yuan "
        "(2016/2017) performance mispricing cluster averaging cross-sectional "
        "ranks of low distress (-Ohlson O-score), 12-1 momentum, gross "
        "profitability, and quarterly ROA (higher = underpriced). JKP group: "
        "NEW; direction: +1; in-sample period: 1967-2013; Stambaugh and Yuan (2016)."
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
    """Return Stambaugh-Yuan performance mispricing composite score."""
    close = as_clean_float(panel["close"])
    gp = as_clean_float(panel["fund:gross_profit"])
    niq = as_clean_float(panel["fund:net_income_q"])
    at = as_clean_float(panel["fund:total_assets"])
    tl = as_clean_float(panel["fund:total_liabilities"])
    ca = as_clean_float(panel["fund:current_assets"])
    cl = as_clean_float(panel["fund:current_liabilities"])
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])

    # Component 1: -Ohlson O-score (lower distress = higher expected return)
    ni_l1 = delay(ni, 252)
    wc = ca - cl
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

    # Component 2: 12-1 price momentum
    mom_12_1 = safe_div(delay(close, 21), delay(close, 252), positive_denom=True) - 1.0

    # Component 3: Gross profitability
    gp_at = safe_div(gp, at, positive_denom=True)

    # Component 4: Quarterly ROA
    roa_q = safe_div(niq, delay(at, 63), positive_denom=True)

    ranked = [
        rank(-as_clean_float(o_score)),
        rank(mom_12_1),
        rank(gp_at),
        rank(roa_q),
    ]
    return _mean_available(ranked)
