"""JKP dolvol_126d: Dollar trading volume (126 trading days).

Reference:
    Brennan, M. J., Chordia, T., & Subrahmanyam, A. (1998). "Alternative Factor
    Specifications, Security Characteristics, and the Cross-Section of Expected
    Stock Returns." Journal of Financial Economics, 49(3), 345-373.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, ts_mean

__alpha_meta__ = {
    "id": "jkp_dolvol_126d",
    "nickname": "Dollar trading volume",
    "theme": ["liquidity", "volume"],
    "formula_latex": r"\frac{1}{126}\sum_{s=0}^{125}\mathrm{VOL}_{t-s}\cdot\mathrm{PRC}_{t-s}",
    "columns_required": ["close", "volume"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 60,
    "notes": (
        "JKP characteristic `dolvol_126d` (HXZ: `Dtv`). Mean daily dollar "
        "trading volume (volume times close price) over the trailing 126 "
        "trading days. JKP group: TRADING FRICTIONS; direction: -1; in-sample "
        "period: 1966-1995; Brennan, Chordia and Subrahmanyam (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 126-day average daily dollar trading volume."""
    dolvol = as_clean_float(panel["volume"]) * as_clean_float(panel["close"])
    return ts_mean(dolvol, window=126, min_periods=60)
