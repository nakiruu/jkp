"""JKP dolvol_var_126d: Coefficient of variation for dollar trading volume (126d).

Reference:
    Chordia, T., Subrahmanyam, A., & Anshuman, V. R. (2001). "Trading Activity
    and Expected Stock Returns." Journal of Financial Economics, 59(1), 3-32.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div, ts_mean, ts_std

__alpha_meta__ = {
    "id": "jkp_dolvol_var_126d",
    "nickname": "Coefficient of variation for dollar trading volume",
    "theme": ["liquidity", "volume"],
    "formula_latex": r"\frac{\sigma_{126d}(\mathrm{DVOL}_{t})}{\mu_{126d}(\mathrm{DVOL}_{t})}",
    "columns_required": ["close", "volume"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 60,
    "notes": (
        "JKP characteristic `dolvol_var_126d` (HXZ: `Cvd`). Rolling 126-day "
        "standard deviation of daily dollar trading volume divided by its "
        "rolling 126-day mean. JKP group: TRADING FRICTIONS; direction: -1; "
        "in-sample period: 1966-1995; Chordia, Subrahmanyam and Anshuman (2001)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 126-day coefficient of variation of daily dollar volume."""
    dolvol = as_clean_float(panel["volume"]) * as_clean_float(panel["close"])
    mean_dv = ts_mean(dolvol, window=126, min_periods=60)
    std_dv = ts_std(dolvol, window=126, min_periods=60)
    return safe_div(std_dv, mean_dv, positive_denom=True)
