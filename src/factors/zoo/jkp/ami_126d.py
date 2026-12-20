"""JKP ami_126d: Amihud Measure (illiquidity, 126 trading days).

Reference:
    Amihud, Y. (2002). "Illiquidity and Stock Returns: Cross-Section and
    Time-Series Effects." Journal of Financial Markets, 5(1), 31-56.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div, simple_ret, ts_mean

__alpha_meta__ = {
    "id": "jkp_ami_126d",
    "nickname": "Amihud Measure",
    "theme": ["liquidity", "microstructure"],
    "formula_latex": r"\frac{1}{126}\sum_{s=0}^{125}\frac{|r_{t-s}|}{\mathrm{VOL}_{t-s}\cdot\mathrm{PRC}_{t-s}}",
    "columns_required": ["close", "volume"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 61,
    "notes": (
        "JKP characteristic `ami_126d` (HXZ: `Ami`). Trailing 126-trading-day "
        "mean of daily absolute return divided by dollar trading volume. JKP "
        "group: TRADING FRICTIONS; direction: +1; in-sample period: 1964-1997; "
        "Amihud (2002)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 126-day Amihud illiquidity ratio."""
    abs_ret = simple_ret(panel["close"]).abs()
    dolvol = as_clean_float(panel["volume"]) * as_clean_float(panel["close"])
    illiq = safe_div(abs_ret, dolvol, positive_denom=True)
    return ts_mean(illiq, window=126, min_periods=60)
