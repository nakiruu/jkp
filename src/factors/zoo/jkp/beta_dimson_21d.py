"""JKP beta_dimson_21d: Dimson beta (21 trading days).

Reference:
    Dimson, E. (1979). "Risk Measurement When Shares Are Subject to Infrequent
    Trading." Journal of Financial Economics, 7(2), 197-226.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, simple_ret

__alpha_meta__ = {
    "id": "jkp_beta_dimson_21d",
    "nickname": "Dimson beta",
    "theme": ["volatility", "liquidity"],
    "formula_latex": r"\hat{\beta}_{-1} + \hat{\beta}_{0} + \hat{\beta}_{+1}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 24,
    "notes": (
        "JKP characteristic `beta_dimson_21d` (HXZ: `βD`). Sum of lag, "
        "contemporaneous, and lead market beta coefficients over a trailing "
        "21-trading-day window, aligned to t-1 so all regressors are strictly "
        "observable at time t (no lookahead). JKP group: TRADING FRICTIONS; "
        "direction: -1; in-sample period: 1955-1974; Dimson (1979)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return lookahead-free 21-day Dimson beta (sum of lag, contemp, lead slopes)."""
    rf = as_clean_float(panel["mkt:rf"])
    ret_i = simple_ret(panel["close"]) - rf
    ret_m = as_clean_float(panel["mkt:ret"]) - rf

    # Align regression at t-1 so lead market return is r_{m,t} (strictly no lookahead)
    y_arr = delay(ret_i, 1).to_numpy(dtype=np.float64)
    x_lag = delay(ret_m, 2).to_numpy(dtype=np.float64)
    x_mid = delay(ret_m, 1).to_numpy(dtype=np.float64)
    x_lead = ret_m.to_numpy(dtype=np.float64)

    n_rows, n_cols = y_arr.shape
    window = 21
    min_periods = 15
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    for t in range(min_periods - 1, n_rows):
        start = max(0, t - window + 1)
        yw = y_arr[start : t + 1]
        xlw = x_lag[start : t + 1]
        xmw = x_mid[start : t + 1]
        xrw = x_lead[start : t + 1]

        for j in range(n_cols):
            yj = yw[:, j]
            x1 = xlw[:, j]
            x2 = xmw[:, j]
            x3 = xrw[:, j]
            mask = np.isfinite(yj) & np.isfinite(x1) & np.isfinite(x2) & np.isfinite(x3)
            if int(mask.sum()) < min_periods:
                continue
            X = np.column_stack([np.ones(int(mask.sum())), x1[mask], x2[mask], x3[mask]])
            coef, _, rank, _ = np.linalg.lstsq(X, yj[mask], rcond=None)
            if rank == 4:
                val = float(coef[1] + coef[2] + coef[3])
                if np.isfinite(val):
                    out[t, j] = val

    return as_clean_float(pd.DataFrame(out, index=ret_i.index, columns=ret_i.columns))
