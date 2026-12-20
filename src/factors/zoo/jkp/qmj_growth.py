"""JKP qmj_growth: Quality minus Junk: Growth.

Reference:
    Asness, C. S., Frazzini, A., & Pedersen, L. H. (2019). "Quality Minus
    Junk." Review of Accounting Studies, 24(1), 34-112.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, rank, safe_div, scaled_change, zscore

__alpha_meta__ = {
    "id": "jkp_qmj_growth",
    "nickname": "Quality minus Junk: Growth",
    "theme": ["quality", "growth"],
    "formula_latex": r"z\!\left(\frac{1}{5}\sum_{k \in \{\Delta\mathrm{GPOA},\,\Delta\mathrm{ROE},\,\Delta\mathrm{ROA},\,\Delta\mathrm{CFOA},\,\Delta\mathrm{GMAR}\}} z(\mathrm{rank}(c_{k,t}))\right)",
    "columns_required": [
        "fund:gross_profit",
        "fund:net_income",
        "fund:operating_cash_flow",
        "fund:total_assets",
        "fund:book_equity",
        "fund:sales",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1261,
    "notes": (
        "JKP characteristic `qmj_growth` (HXZ: N/A). Asness, Frazzini and "
        "Pedersen (2018/2019) QMJ growth pillar combining rank z-scores of "
        "5-year (1260-day) scaled growth in GPOA, ROE, ROA, CFOA, and gross "
        "margin. JKP group: NEW; direction: +1; in-sample period: 1957-2016; "
        "Asness, Frazzini and Pedersen (2018)."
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
    """Return QMJ 5-year profitability growth pillar z-score."""
    gp = as_clean_float(panel["fund:gross_profit"])
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])
    at = as_clean_float(panel["fund:total_assets"])
    be = as_clean_float(panel["fund:book_equity"])
    sale = as_clean_float(panel["fund:sales"])

    dgpoa = scaled_change(gp, at, 1260, positive_denom=True)
    droe = scaled_change(ni, be, 1260, positive_denom=True)
    droa = scaled_change(ni, at, 1260, positive_denom=True)
    dcfoa = scaled_change(ocf, at, 1260, positive_denom=True)
    dgmar = scaled_change(gp, sale, 1260, positive_denom=True)

    z_components = [
        zscore(rank(dgpoa)),
        zscore(rank(droe)),
        zscore(rank(droa)),
        zscore(rank(dcfoa)),
        zscore(rank(dgmar)),
    ]
    return zscore(_mean_available(z_components))
