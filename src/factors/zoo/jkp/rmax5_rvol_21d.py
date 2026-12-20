"""JKP rmax5_rvol_21d: Highest 5 days of return scaled by volatility (21 days).

Reference:
    Asness, C., Frazzini, A., Gormsen, N. J., & Pedersen, L. H. (2020).
    "Betting Against Correlation: Testing Theories of the Low-Risk Effect."
    Journal of Financial Economics, 135(3), 629-652.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, simple_ret, ts_std, ts_topk_mean

__alpha_meta__ = {
    "id": "jkp_rmax5_rvol_21d",
    "nickname": "Highest 5 days of return scaled by volatility",
    "theme": ["volatility", "sentiment"],
    "formula_latex": r"\frac{\mathrm{RMAX5}_{21d}}{\sigma_{21d}(r_{i,t})}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `rmax5_rvol_21d` (HXZ: N/A). Average of the 5 "
        "highest daily returns over the trailing 21 trading days divided by "
        "21-day return volatility. JKP group: NEW; direction: -1; in-sample "
        "period: 1925-2015; Asness, Frazzini, Gormsen and Pedersen (2020)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day top-5 average daily return scaled by 21-day volatility."""
    ret = simple_ret(panel["close"])
    rmax5 = ts_topk_mean(ret, window=21, k=5, min_periods=15)
    rvol = ts_std(ret, window=21, min_periods=15)
    return safe_div(rmax5, rvol, positive_denom=True)
