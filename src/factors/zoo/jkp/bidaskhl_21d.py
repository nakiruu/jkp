"""JKP bidaskhl_21d: The high-low bid-ask spread (Corwin-Schultz, 21 days).

Reference:
    Corwin, S. A., & Schultz, P. (2012). "A Simple Way to Estimate Bid-Ask
    Spreads from Daily High and Low Prices." Journal of Finance, 67(2), 719-760.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div, ts_mean

__alpha_meta__ = {
    "id": "jkp_bidaskhl_21d",
    "nickname": "The high-low bid-ask spread",
    "theme": ["liquidity", "microstructure"],
    "formula_latex": r"\frac{1}{21}\sum_{s=0}^{20}\frac{2(e^{\alpha_{t-s}}-1)}{1+e^{\alpha_{t-s}}}",
    "columns_required": ["high", "low"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `bidaskhl_21d` (HXZ: `Shl`). Trailing 21-day mean "
        "of Corwin-Schultz (2012) two-day high-low bid-ask spread estimates "
        "(negative daily alpha floored at zero). JKP group: TRADING FRICTIONS; "
        "direction: +1; in-sample period: 1927-2006; Corwin and Schultz (2012)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day Corwin-Schultz high-low bid-ask spread estimator."""
    high = as_clean_float(panel["high"])
    low = as_clean_float(panel["low"])
    h = high.where(high > 0.0)
    l = low.where(low > 0.0)

    ratio_1d = safe_div(h, l, positive_denom=True)
    ratio_1d = ratio_1d.where(ratio_1d >= 1.0)
    hl1 = as_clean_float(np.log(ratio_1d) ** 2)
    beta = hl1 + delay(hl1, 1)

    h2 = as_clean_float(np.maximum(h, delay(h, 1)))
    l2 = as_clean_float(np.minimum(l, delay(l, 1)))
    ratio_2d = safe_div(h2, l2, positive_denom=True)
    ratio_2d = ratio_2d.where(ratio_2d >= 1.0)
    gamma = as_clean_float(np.log(ratio_2d) ** 2)

    denom_const = 3.0 - 2.0 * np.sqrt(2.0)
    alpha = (np.sqrt(2.0 * beta) - np.sqrt(beta)) / denom_const - np.sqrt(gamma / denom_const)
    alpha = as_clean_float(alpha).clip(lower=0.0)

    exp_alpha = as_clean_float(np.exp(alpha))
    spread = safe_div(2.0 * (exp_alpha - 1.0), 1.0 + exp_alpha, positive_denom=True)
    return ts_mean(spread, window=21, min_periods=12)
