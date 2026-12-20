"""JKP f_score: Piotroski F-score.

Reference:
    Piotroski, J. D. (2000). "Value Investing: The Use of Historical Financial
    Statement Information to Separate Winners from Losers." Journal of
    Accounting Research, 38(Supplement), 1-41.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_f_score",
    "nickname": "Pitroski F-score",
    "theme": ["quality"],
    "formula_latex": r"F_{t} = \mathbf{1}_{\mathrm{ROA}>0} + \mathbf{1}_{\mathrm{CFO}>0} + \mathbf{1}_{\Delta\mathrm{ROA}>0} + \mathbf{1}_{\mathrm{CFO}>\mathrm{ROA}} + \mathbf{1}_{\Delta\mathrm{LEV}<0} + \mathbf{1}_{\Delta\mathrm{LIQ}>0} + \mathbf{1}_{\Delta\mathrm{SHS}\le 0} + \mathbf{1}_{\Delta\mathrm{GM}>0} + \mathbf{1}_{\Delta\mathrm{ATO}>0}",
    "columns_required": [
        "fund:net_income",
        "fund:operating_cash_flow",
        "fund:total_assets",
        "fund:long_term_debt",
        "fund:current_assets",
        "fund:current_liabilities",
        "fund:shares_outstanding",
        "fund:gross_profit",
        "fund:sales",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 505,
    "notes": (
        "JKP characteristic `f_score` (HXZ: `F`). 9-point Piotroski (2000) "
        "fundamental strength score summing binary profitability, leverage/"
        "liquidity, and operating efficiency signals (NaN-preserving). JKP "
        "group: Profitability; direction: +1; in-sample period: 1976-1996; "
        "Piotroski (2000)."
    ),
}


def _indicator(cond: pd.DataFrame, valid_mask: pd.DataFrame) -> pd.DataFrame:
    """Convert boolean condition to float64 1.0/0.0 while preserving NaNs."""
    return cond.astype(np.float64).where(valid_mask)


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the 9-point Piotroski F-score."""
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])
    at = as_clean_float(panel["fund:total_assets"])
    ltd = as_clean_float(panel["fund:long_term_debt"])
    ca = as_clean_float(panel["fund:current_assets"])
    cl = as_clean_float(panel["fund:current_liabilities"])
    shs = as_clean_float(panel["fund:shares_outstanding"])
    gp = as_clean_float(panel["fund:gross_profit"])
    sale = as_clean_float(panel["fund:sales"])

    at_l1 = delay(at, 252)
    roa = safe_div(ni, at_l1, positive_denom=True)
    cfo = safe_div(ocf, at_l1, positive_denom=True)
    droa = delta(roa, 252)

    avg_at = 0.5 * (at + at_l1)
    lev = safe_div(ltd, avg_at, positive_denom=True)
    dlev = delta(lev, 252)

    cr = safe_div(ca, cl, positive_denom=True)
    dcr = delta(cr, 252)

    dshs = delta(shs, 252)

    gm = safe_div(gp, sale, positive_denom=True)
    dgm = delta(gm, 252)

    ato = safe_div(sale, at_l1, positive_denom=True)
    dato = delta(ato, 252)

    f_roa = _indicator(roa > 0.0, roa.notna())
    f_cfo = _indicator(cfo > 0.0, cfo.notna())
    f_droa = _indicator(droa > 0.0, droa.notna())
    f_acc = _indicator(cfo > roa, cfo.notna() & roa.notna())
    f_dlev = _indicator(dlev < 0.0, dlev.notna())
    f_dliq = _indicator(dcr > 0.0, dcr.notna())
    f_eqoff = _indicator(dshs <= 0.0, dshs.notna())
    f_dgm = _indicator(dgm > 0.0, dgm.notna())
    f_dato = _indicator(dato > 0.0, dato.notna())

    score = f_roa + f_cfo + f_droa + f_acc + f_dlev + f_dliq + f_eqoff + f_dgm + f_dato
    return as_clean_float(score)
