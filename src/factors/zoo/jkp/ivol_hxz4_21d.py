"""JKP ivol_hxz4_21d: Idiosyncratic volatility from the q-factor model.

Reference:
    Hou, K., Xue, C., & Zhang, L. (2015). "Digesting Anomalies: An Investment
    Approach." Review of Financial Studies, 28(3), 650-705.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_resid_std

__alpha_meta__ = {
    "id": "jkp_ivol_hxz4_21d",
    "nickname": "Idiosyncratic volatility from the q-factor model",
    "theme": ["volatility"],
    "formula_latex": r"\sqrt{\frac{1}{N-1}\sum_{s=0}^{20} \hat{\varepsilon}_{i,t-s}^{2}}",
    "columns_required": ["close", "mkt:ret", "mkt:rf", "mkt:me", "mkt:ia", "mkt:roe"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `ivol_hxz4_21d` (HXZ: `Ivq`). Standard deviation of "
        "daily residuals from a trailing 21-trading-day Hou-Xue-Zhang 4-factor "
        "(q-factor) regression. JKP group: TRADING FRICTIONS; direction: -1; "
        "in-sample period: 1967-2016; Hou, Xue and Zhang (2015, 2020)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day idiosyncratic volatility relative to HXZ q-factor model."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    me = as_clean_float(panel["mkt:me"])
    ia = as_clean_float(panel["mkt:ia"])
    roe = as_clean_float(panel["mkt:roe"])
    return ts_resid_std(excess_ret, [mkt_excess, me, ia, roe], window=21, min_periods=15)
