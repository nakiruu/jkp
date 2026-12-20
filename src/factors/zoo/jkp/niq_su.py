"""JKP niq_su: Standardized earnings surprise (SUE).

Reference:
    Foster, G., Olsen, C., & Shevlin, T. (1984). "Earnings Releases, Anomalies,
    and the Behavior of Security Returns." Accounting Review, 59(4), 574-603.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_niq_su",
    "nickname": "Standardized earnings surprise",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\Delta_{4q}\mathrm{NIQ}_{t} - \mu_{8q}(\Delta_{4q}\mathrm{NIQ})}{\sigma_{8q}(\Delta_{4q}\mathrm{NIQ})}",
    "columns_required": ["fund:net_income_q"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 757,
    "notes": (
        "JKP characteristic `niq_su` (HXZ: `Sue`). Seasonal 4-quarter change in "
        "quarterly net income standardized by the mean and standard deviation of "
        "the prior 8 quarterly seasonal changes (~63 trading days/quarter). JKP "
        "group: Momentum; direction: +1; in-sample period: 1974-1981; Foster, "
        "Olsen and Shevlin (1984)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return standardized unexpected quarterly earnings (SUE)."""
    niq = as_clean_float(panel["fund:net_income_q"])
    yoy = delta(niq, 252)
    lags = np.stack([delay(yoy, k * 63).to_numpy(dtype=np.float64) for k in range(1, 9)], axis=0)
    valid = np.isfinite(lags)
    valid_count = np.sum(valid, axis=0)
    safe_lags = np.where(valid, lags, 0.0)
    denom_mean = np.where(valid_count >= 4, valid_count, np.nan)
    mean_arr = np.sum(safe_lags, axis=0) / denom_mean
    sq_diff = np.where(valid, (safe_lags - mean_arr) ** 2, 0.0)
    denom_std = np.where(valid_count >= 4, valid_count - 1.0, np.nan)
    std_arr = np.sqrt(np.sum(sq_diff, axis=0) / denom_std)
    drift = pd.DataFrame(mean_arr, index=niq.index, columns=niq.columns)
    sigma = pd.DataFrame(std_arr, index=niq.index, columns=niq.columns)
    return safe_div(yoy - drift, sigma, positive_denom=True)
