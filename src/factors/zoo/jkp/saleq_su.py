"""JKP saleq_su: Standardized Revenue surprise (SUR).

Reference:
    Jegadeesh, N., & Livnat, J. (2006). "Revenue Surprises and Stock Returns."
    Journal of Accounting and Economics, 41(1-2), 147-171.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_saleq_su",
    "nickname": "Standardized Revenue surprise",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\Delta_{4q}\mathrm{SALEQ}_{t} - \mu_{8q}(\Delta_{4q}\mathrm{SALEQ})}{\sigma_{8q}(\Delta_{4q}\mathrm{SALEQ})}",
    "columns_required": ["fund:revenue_q"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 757,
    "notes": (
        "JKP characteristic `saleq_su` (HXZ: `Rs`). Seasonal 4-quarter change "
        "in quarterly revenue standardized by the mean and standard deviation "
        "of the prior 8 quarterly seasonal changes (~63 trading days/quarter). "
        "JKP group: Momentum; direction: +1; in-sample period: 1987-2003; "
        "Jegadeesh and Livnat (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return standardized unexpected quarterly revenue (SUR)."""
    saleq = as_clean_float(panel["fund:revenue_q"])
    yoy = delta(saleq, 252)
    lags = np.stack([delay(yoy, k * 63).to_numpy(dtype=np.float64) for k in range(1, 9)], axis=0)
    valid = np.isfinite(lags)
    valid_count = np.sum(valid, axis=0)
    safe_lags = np.where(valid, lags, 0.0)
    denom_mean = np.where(valid_count >= 4, valid_count, np.nan)
    mean_arr = np.sum(safe_lags, axis=0) / denom_mean
    sq_diff = np.where(valid, (safe_lags - mean_arr) ** 2, 0.0)
    denom_std = np.where(valid_count >= 4, valid_count - 1.0, np.nan)
    std_arr = np.sqrt(np.sum(sq_diff, axis=0) / denom_std)
    drift = pd.DataFrame(mean_arr, index=saleq.index, columns=saleq.columns)
    sigma = pd.DataFrame(std_arr, index=saleq.index, columns=saleq.columns)
    return safe_div(yoy - drift, sigma, positive_denom=True)
