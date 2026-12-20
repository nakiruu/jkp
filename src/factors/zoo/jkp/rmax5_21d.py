"""JKP rmax5_21d: Highest 5 days of return (21 trading days).

Reference:
    Bali, T. G., Brown, S. J., Murray, S., & Tang, Y. (2017). "A Lottery-Demand-
    Based Explanation of the Beta Anomaly." Journal of Financial and
    Quantitative Analysis, 52(6), 2369-2397.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import simple_ret, ts_topk_mean

__alpha_meta__ = {
    "id": "jkp_rmax5_21d",
    "nickname": "Highest 5 days of return",
    "theme": ["volatility", "sentiment"],
    "formula_latex": r"\frac{1}{5}\sum_{k=1}^{5} r_{i,(k),21d}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `rmax5_21d` (HXZ: N/A). Average of the 5 highest "
        "daily simple returns over the trailing 21 trading days. JKP group: "
        "NEW; direction: -1; in-sample period: 1993-2012; Bali, Brown, Murray "
        "and Tang (2017)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return average of the 5 highest daily returns over the past 21 days."""
    return ts_topk_mean(simple_ret(panel["close"]), window=21, k=5, min_periods=15)
