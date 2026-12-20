"""JKP mispricing_mgmt: Mispricing factor: Management.

Reference:
    Stambaugh, R. F., & Yuan, Y. (2017). "Mispricing Factors." Review of
    Financial Studies, 30(4), 1270-1315.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, pct_change, rank, safe_div

__alpha_meta__ = {
    "id": "jkp_mispricing_mgmt",
    "nickname": "Mispricing factor: Management",
    "theme": ["quality", "value"],
    "formula_latex": r"\frac{1}{K}\sum_{k \in \{\mathrm{-NSI},\,\mathrm{-CEI},\,\mathrm{-ACC},\,\mathrm{-NOA},\,\mathrm{-AG},\,\mathrm{-INV}\}} \mathrm{rank}(c_{k,t})",
    "columns_required": [
        "close",
        "val:market_cap",
        "fund:shares_outstanding",
        "fund:net_income",
        "fund:operating_cash_flow",
        "fund:total_assets",
        "fund:cash",
        "fund:total_liabilities",
        "fund:total_debt",
        "fund:capex",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `mispricing_mgmt` (HXZ: N/A). Stambaugh and Yuan "
        "(2016/2017) management mispricing cluster averaging cross-sectional "
        "ranks of negated net stock issues, composite equity issuance, "
        "accruals, net operating assets, asset growth, and investment-to-assets "
        "(higher = underpriced). JKP group: NEW; direction: +1; in-sample "
        "period: 1967-2013; Stambaugh and Yuan (2016)."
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
    """Return Stambaugh-Yuan management mispricing composite score."""
    close = as_clean_float(panel["close"])
    me = as_clean_float(panel["val:market_cap"])
    shs = as_clean_float(panel["fund:shares_outstanding"])
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])
    at = as_clean_float(panel["fund:total_assets"])
    cash = as_clean_float(panel["fund:cash"])
    tl = as_clean_float(panel["fund:total_liabilities"])
    debt = as_clean_float(panel["fund:total_debt"])
    capex = as_clean_float(panel["fund:capex"])

    # 1. Net stock issues (lower = better)
    nsi = pct_change(shs, 252, positive_denom=True)

    # 2. Composite equity issuance (lower = better)
    me_ratio = safe_div(me, delay(me, 252), positive_denom=True)
    px_ratio = safe_div(close, delay(close, 252), positive_denom=True)
    cei = as_clean_float(np.log(me_ratio.where(me_ratio > 0.0))) - as_clean_float(
        np.log(px_ratio.where(px_ratio > 0.0))
    )

    # 3. Accruals (lower = better)
    acc = safe_div(ni - ocf, at, positive_denom=True)

    # 4. Net operating assets (lower = better)
    noa = safe_div((at - cash) - (tl - debt), at, positive_denom=True)

    # 5. Asset growth (lower = better)
    ag = pct_change(at, 252, positive_denom=True)

    # 6. Investment-to-assets (lower = better)
    inv = safe_div(capex, delay(at, 252), positive_denom=True)

    ranked = [
        rank(-nsi),
        rank(-cei),
        rank(-acc),
        rank(-noa),
        rank(-ag),
        rank(-inv),
    ]
    return _mean_available(ranked)
