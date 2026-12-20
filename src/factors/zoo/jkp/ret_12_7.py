"""JKP ret_12_7: Price momentum t-12 to t-7 (echo / intermediate-horizon momentum).

Reference:
    Novy-Marx, R. (2012). "Is Momentum Really Momentum?" Journal of Financial
    Economics, 103(3), 429-453.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_ret_12_7",
    "nickname": "Price momentum t-12 to t-7",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\mathrm{RI}_{t-147}}{\mathrm{RI}_{t-252}} - 1",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ret_12_7` (HXZ: N/A). Intermediate-horizon "
        "cumulative return from t-12 months (252 trading days) to t-7 months "
        "(147 trading days). JKP group: NEW; direction: +1; in-sample period: "
        "1925-2010; Novy-Marx (2012)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cumulative return from t-12 months to t-7 months."""
    close = panel["close"]
    return safe_div(delay(close, 147), delay(close, 252), positive_denom=True) - 1.0
