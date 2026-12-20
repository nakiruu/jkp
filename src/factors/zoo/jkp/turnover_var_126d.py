"""JKP turnover_var_126d: Coefficient of variation for share turnover (126 days).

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
    "id": "jkp_turnover_var_126d",
    "nickname": "Coefficient of variation for share turnover",
    "theme": ["liquidity", "volume"],
    "formula_latex": r"\frac{\sigma_{126d}(\mathrm{TUR}_{t})}{\mu_{126d}(\mathrm{TUR}_{t})}",
    "columns_required": ["close", "volume", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 60,
    "notes": (
        "JKP characteristic `turnover_var_126d` (HXZ: `Cvt`). Rolling 126-day "
        "standard deviation of daily share turnover divided by its rolling "
        "126-day mean. JKP group: TRADING FRICTIONS; direction: -1; in-sample "
        "period: 1966-1995; Chordia, Subrahmanyam and Anshuman (2001)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 126-day coefficient of variation of daily share turnover."""
    dolvol = as_clean_float(panel["volume"]) * as_clean_float(panel["close"])
    turnover = safe_div(dolvol, panel["val:market_cap"], positive_denom=True)
    mean_tur = ts_mean(turnover, window=126, min_periods=60)
    std_tur = ts_std(turnover, window=126, min_periods=60)
    return safe_div(std_tur, mean_tur, positive_denom=True)
