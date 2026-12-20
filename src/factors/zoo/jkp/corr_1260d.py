"""JKP corr_1260d: Market correlation (5 years / 1260 trading days).

Reference:
    Asness, C., Frazzini, A., Gormsen, N. J., & Pedersen, L. H. (2020).
    "Betting Against Correlation: Testing Theories of the Low-Risk Effect."
    Journal of Financial Economics, 135(3), 629-652.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_corr, ts_sum

__alpha_meta__ = {
    "id": "jkp_corr_1260d",
    "nickname": "Market correlation",
    "theme": ["volatility"],
    "formula_latex": r"\hat{\rho}_{1260d}\!\left(r_{i}^{(3d)},\, r_{m}^{(3d)}\right)",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 255,
    "notes": (
        "JKP characteristic `corr_1260d` (HXZ: N/A). Rolling 5-year (1260 "
        "trading days) correlation of overlapping 3-day log excess stock "
        "returns with overlapping 3-day log excess market returns. JKP group: "
        "NEW; direction: -1; in-sample period: 1925-2015; Asness, Frazzini, "
        "Gormsen and Pedersen (2020)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1260-day rolling market correlation of 3-day log returns."""
    rf = as_clean_float(panel["mkt:rf"])
    ret_i = simple_ret(panel["close"]) - rf
    ret_m = as_clean_float(panel["mkt:ret"]) - rf

    log_i = as_clean_float(np.log1p(ret_i.where(ret_i > -1.0)))
    log_m = as_clean_float(np.log1p(ret_m.where(ret_m > -1.0)))
    r3_i = ts_sum(log_i, window=3, min_periods=3)
    r3_m = ts_sum(log_m, window=3, min_periods=3)
    return ts_corr(r3_i, r3_m, window=1260, min_periods=252)
