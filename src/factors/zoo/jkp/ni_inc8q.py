"""JKP ni_inc8q: Number of consecutive quarters with earnings increases.

Reference:
    Barth, M. E., Elliott, J. A., & Finn, M. W. (1999). "Market Rewards
    Associated with Patterns of Increasing Earnings." Journal of Accounting
    Research, 37(2), 387-413.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, delta

__alpha_meta__ = {
    "id": "jkp_ni_inc8q",
    "nickname": "Number of consecutive quarters with earnings increases",
    "theme": ["momentum", "growth"],
    "formula_latex": r"\sum_{k=0}^{7} \prod_{j=0}^{k} \mathbf{1}\!\left(\mathrm{NIQ}_{t-j} > \mathrm{NIQ}_{t-j-4q}\right)",
    "columns_required": ["fund:net_income_q"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ni_inc8q` (HXZ: `Nei`). Count of consecutive "
        "quarters (up to 8) with positive year-over-year quarterly earnings "
        "changes (~63 trading days/quarter). JKP group: Momentum; direction: "
        "+1; in-sample period: 1982-1992; Barth, Elliott and Finn (1999)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return consecutive quarters (0..8) with year-over-year earnings increases."""
    niq = as_clean_float(panel["fund:net_income_q"])
    yoy = delta(niq, 252)
    yoy_arr = yoy.to_numpy(dtype=np.float64)
    has_current = np.isfinite(yoy_arr)

    count = np.zeros_like(yoy_arr, dtype=np.float64)
    streak_alive = has_current.copy()

    for k in range(8):
        lag_df = yoy if k == 0 else delay(yoy, k * 63)
        lag_arr = lag_df.to_numpy(dtype=np.float64)
        increased = np.isfinite(lag_arr) & (lag_arr > 0.0)
        streak_alive &= increased
        count += streak_alive.astype(np.float64)

    result = np.where(has_current, count, np.nan)
    return as_clean_float(pd.DataFrame(result, index=niq.index, columns=niq.columns))
