"""JKP betabab_1260d: Frazzini-Pedersen market beta (Betting Against Beta).

Reference:
    Frazzini, A., & Pedersen, L. H. (2014). "Betting Against Beta." Journal of
    Financial Economics, 111(1), 1-25.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, safe_div, simple_ret, ts_corr, ts_std, ts_sum

__alpha_meta__ = {
    "id": "jkp_betabab_1260d",
    "nickname": "Frazzini-Pedersen market beta",
    "theme": ["volatility"],
    "formula_latex": r"\hat{\rho}_{1260d}\!\left(r_{i}^{(3d)},\, r_{m}^{(3d)}\right)\frac{\hat{\sigma}_{252d}(r_{i})}{\hat{\sigma}_{252d}(r_{m})}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 255,
    "notes": (
        "JKP characteristic `betabab_1260d` (HXZ: `βFP`). Frazzini-Pedersen "
        "market beta combining 5-year (1260-day) correlation of overlapping "
        "3-day log returns with 1-year (252-day) ratio of daily return "
        "volatilities. JKP group: TRADING FRICTIONS; direction: -1; in-sample "
        "period: 1926-2012; Frazzini and Pedersen (2014)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return Frazzini-Pedersen market beta."""
    rf = as_clean_float(panel["mkt:rf"])
    ret_i = simple_ret(panel["close"]) - rf
    ret_m = as_clean_float(panel["mkt:ret"]) - rf

    sigma_i = ts_std(ret_i, window=252, min_periods=120)
    sigma_m = ts_std(ret_m, window=252, min_periods=120)

    log_i = as_clean_float(np.log1p(ret_i.where(ret_i > -1.0)))
    log_m = as_clean_float(np.log1p(ret_m.where(ret_m > -1.0)))
    r3_i = ts_sum(log_i, window=3, min_periods=3)
    r3_m = ts_sum(log_m, window=3, min_periods=3)

    rho = ts_corr(r3_i, r3_m, window=1260, min_periods=252)
    return as_clean_float(rho * safe_div(sigma_i, sigma_m, positive_denom=True))
