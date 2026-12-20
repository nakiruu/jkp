"""JKP betadown_252d: Downside beta (252 trading days).

Reference:
    Ang, A., Chen, J., & Xing, Y. (2006). "Downside Risk." Review of Financial
    Studies, 19(4), 1191-1239.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, simple_ret

__alpha_meta__ = {
    "id": "jkp_betadown_252d",
    "nickname": "Downside beta",
    "theme": ["volatility"],
    "formula_latex": r"\frac{\mathrm{Cov}(r_{i},\, r_{m} \mid r_{m} < \mu_{m})}{\mathrm{Var}(r_{m} \mid r_{m} < \mu_{m})}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 121,
    "notes": (
        "JKP characteristic `betadown_252d` (HXZ: `β-`). Rolling 252-day "
        "market beta estimated conditional on market excess returns being "
        "below their trailing window mean. JKP group: TRADING FRICTIONS; "
        "direction: -1; in-sample period: 1963-2001; Ang, Chen and Xing (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 252-day rolling downside market beta."""
    rf = as_clean_float(panel["mkt:rf"])
    ret_i = simple_ret(panel["close"]) - rf
    ret_m = as_clean_float(panel["mkt:ret"]) - rf

    ri = ret_i.to_numpy(dtype=np.float64)
    rm = ret_m.to_numpy(dtype=np.float64)
    n_rows, n_cols = ri.shape
    window = 252
    min_total = 120
    min_down = 10
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    for t in range(min_total - 1, n_rows):
        start = max(0, t - window + 1)
        ri_w = ri[start : t + 1]
        rm_w = rm[start : t + 1]
        valid = np.isfinite(ri_w) & np.isfinite(rm_w)
        counts = valid.sum(axis=0)
        for j in range(n_cols):
            if counts[j] < min_total:
                continue
            mask = valid[:, j]
            xi = ri_w[mask, j]
            xm = rm_w[mask, j]
            down = xm < xm.mean()
            if int(down.sum()) < min_down:
                continue
            xi_d = xi[down]
            xm_d = xm[down]
            di = xi_d - xi_d.mean()
            dm = xm_d - xm_d.mean()
            var_m = float(np.dot(dm, dm))
            if var_m > 0.0 and np.isfinite(var_m):
                val = float(np.dot(di, dm)) / var_m
                if np.isfinite(val):
                    out[t, j] = val

    return as_clean_float(pd.DataFrame(out, index=ret_i.index, columns=ret_i.columns))
