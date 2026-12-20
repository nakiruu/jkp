"""JKP coskew_21d: Coskewness (21 trading days).

Reference:
    Harvey, C. R., & Siddique, A. (2000). "Conditional Skewness in Asset
    Pricing Tests." Journal of Finance, 55(3), 1263-1295.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, simple_ret

__alpha_meta__ = {
    "id": "jkp_coskew_21d",
    "nickname": "Coskewness",
    "theme": ["volatility"],
    "formula_latex": r"\frac{\mathbb{E}[(r_{i}-\mu_{i})(r_{m}-\mu_{m})^{2}]}{\sqrt{\mathbb{E}[(r_{i}-\mu_{i})^{2}]}\,\mathbb{E}[(r_{m}-\mu_{m})^{2}]}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `coskew_21d` (HXZ: `Cs`). Rolling 21-trading-day "
        "standardized coskewness of excess stock returns with squared demeaned "
        "excess market returns. JKP group: TRADING FRICTIONS; direction: -1; "
        "in-sample period: 1963-1993; Harvey and Siddique (2000)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day rolling Harvey-Siddique coskewness."""
    rf = as_clean_float(panel["mkt:rf"])
    ret_i = simple_ret(panel["close"]) - rf
    ret_m = as_clean_float(panel["mkt:ret"]) - rf

    ri = ret_i.to_numpy(dtype=np.float64)
    rm = ret_m.to_numpy(dtype=np.float64)
    n_rows, n_cols = ri.shape
    window = 21
    min_periods = 15
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    for t in range(min_periods - 1, n_rows):
        start = max(0, t - window + 1)
        ri_w = ri[start : t + 1]
        rm_w = rm[start : t + 1]
        valid = np.isfinite(ri_w) & np.isfinite(rm_w)
        counts = valid.sum(axis=0)
        for j in range(n_cols):
            if counts[j] < min_periods:
                continue
            mask = valid[:, j]
            xi = ri_w[mask, j]
            xm = rm_w[mask, j]
            di = xi - xi.mean()
            dm = xm - xm.mean()
            var_i = float(np.mean(di * di))
            var_m = float(np.mean(dm * dm))
            denom = np.sqrt(var_i) * var_m
            if denom > 0.0 and np.isfinite(denom):
                val = float(np.mean(di * dm * dm)) / denom
                if np.isfinite(val):
                    out[t, j] = val

    return as_clean_float(pd.DataFrame(out, index=ret_i.index, columns=ret_i.columns))
