"""JKP iskew_capm_21d: Idiosyncratic skewness from the CAPM (21 trading days).

Reference:
    Bali, T. G., Engle, R. F., & Murray, S. (2016). Empirical Asset Pricing:
    The Cross Section of Stock Returns. John Wiley & Sons.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_resid_skew

__alpha_meta__ = {
    "id": "jkp_iskew_capm_21d",
    "nickname": "Idiosyncratic skewness from the CAPM",
    "theme": ["volatility"],
    "formula_latex": r"\mathrm{Skew}_{21d}(\hat{\varepsilon}_{i,t}^{\mathrm{CAPM}})",
    "columns_required": ["close", "mkt:ret", "mkt:rf"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `iskew_capm_21d` (HXZ: `Isc`). Skewness of daily "
        "CAPM regression residuals over the trailing 21 trading days. JKP "
        "group: TRADING FRICTIONS; direction: -1; in-sample period: 1967-2016; "
        "Hou, Xue and Zhang (2020) / Jensen, Kelly and Pedersen (2023)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day skewness of CAPM residuals."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    return ts_resid_skew(excess_ret, [mkt_excess], window=21, min_periods=15)
