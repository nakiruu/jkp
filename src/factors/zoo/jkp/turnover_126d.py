"""JKP turnover_126d: Share turnover (126 trading days).

Reference:
    Datar, V. T., Naik, N. Y., & Radcliffe, R. (1998). "Liquidity and Stock
    Returns: An Alternative Test." Journal of Financial Markets, 1(2), 203-219.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div, ts_mean

__alpha_meta__ = {
    "id": "jkp_turnover_126d",
    "nickname": "Share turnover",
    "theme": ["liquidity", "volume"],
    "formula_latex": r"\frac{1}{126}\sum_{s=0}^{125}\frac{\mathrm{VOL}_{t-s}\cdot\mathrm{PRC}_{t-s}}{\mathrm{ME}_{t-s}}",
    "columns_required": ["close", "volume", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 60,
    "notes": (
        "JKP characteristic `turnover_126d` (HXZ: `Tur`). Mean daily share "
        "turnover (dollar volume divided by market capitalization) over the "
        "trailing 126 trading days. JKP group: TRADING FRICTIONS; direction: "
        "-1; in-sample period: 1963-1991; Datar, Naik and Radcliffe (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 126-day average daily share turnover."""
    dolvol = as_clean_float(panel["volume"]) * as_clean_float(panel["close"])
    turnover = safe_div(dolvol, panel["val:market_cap"], positive_denom=True)
    return ts_mean(turnover, window=126, min_periods=60)
