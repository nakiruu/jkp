"""JKP ivol_capm_252d: Idiosyncratic volatility from the CAPM (252 days).

Reference:
    Ali, A., Hwang, L.-S., & Trombley, M. A. (2003). "Arbitrage Risk and the
    Book-to-Market Anomaly." Journal of Financial Economics, 69(2), 355-373.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_resid_std

__alpha_meta__ = {
    "id": "jkp_ivol_capm_252d",
    "nickname": "Idiosyncratic volatility from the CAPM (252 days)",
    "theme": ["volatility"],
    "formula_latex": r"\sqrt{\frac{1}{N-1}\sum_{s=0}^{251} \hat{\varepsilon}_{i,t-s}^{2}}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 121,
    "notes": (
        "JKP characteristic `ivol_capm_252d` (HXZ: `Iv`). Standard deviation of "
        "daily CAPM residuals over a trailing 252-trading-day window. JKP "
        "group: TRADING FRICTIONS; direction: -1; in-sample period: 1976-1997; "
        "Ali, Hwang and Trombley (2003)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 252-day CAPM idiosyncratic volatility."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    return ts_resid_std(excess_ret, [mkt_excess], window=252, min_periods=120)
