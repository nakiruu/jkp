"""JKP ivol_capm_21d: Idiosyncratic volatility from the CAPM (21 days).

Reference:
    Ang, A., Hodrick, R. J., Xing, Y., & Zhang, X. (2006). "The Cross-Section
    of Volatility and Expected Returns." Journal of Finance, 61(1), 259-299.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_resid_std

__alpha_meta__ = {
    "id": "jkp_ivol_capm_21d",
    "nickname": "Idiosyncratic volatility from the CAPM (21 days)",
    "theme": ["volatility"],
    "formula_latex": r"\sqrt{\frac{1}{N-1}\sum_{s=0}^{20} \hat{\varepsilon}_{i,t-s}^{2}}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `ivol_capm_21d` (HXZ: `Ivc`). Standard deviation "
        "of daily CAPM residuals over a trailing 21-trading-day window. JKP "
        "group: TRADING FRICTIONS; direction: -1; in-sample period: 1967-2016; "
        "Hou, Xue and Zhang (2020) / Jensen, Kelly and Pedersen (2023)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day CAPM idiosyncratic volatility."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    return ts_resid_std(excess_ret, [mkt_excess], window=21, min_periods=15)
