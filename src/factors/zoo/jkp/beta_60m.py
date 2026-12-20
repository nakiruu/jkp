"""JKP beta_60m: Market Beta (60 months / 1260 trading days).

Reference:
    Fama, E. F., & MacBeth, J. D. (1973). "Risk, Return, and Equilibrium:
    Empirical Tests." Journal of Political Economy, 81(3), 607-636.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_beta

__alpha_meta__ = {
    "id": "jkp_beta_60m",
    "nickname": "Market Beta",
    "theme": ["volatility"],
    "formula_latex": r"\frac{\mathrm{Cov}_{1260d}(r_{i}-r_{f},\, r_{m}-r_{f})}{\mathrm{Var}_{1260d}(r_{m}-r_{f})}",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `beta_60m` (HXZ: `β`). Rolling 60-month (1260 "
        "trading days) CAPM market beta of excess stock returns on excess "
        "market returns. JKP group: TRADING FRICTIONS; direction: -1; "
        "in-sample period: 1935-1968; Fama and MacBeth (1973)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 60-month (1260-day) rolling market beta."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    return ts_beta(excess_ret, mkt_excess, window=1260, min_periods=252)
