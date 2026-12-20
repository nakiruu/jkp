"""JKP iskew_ff3_21d: Idiosyncratic skewness from the Fama-French 3-factor model.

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
    "id": "jkp_iskew_ff3_21d",
    "nickname": "Idiosyncratic skewness from the Fama-French 3-factor model",
    "theme": ["volatility"],
    "formula_latex": r"\mathrm{Skew}_{21d}(\hat{\varepsilon}_{i,t}^{\mathrm{FF3}})",
    "columns_required": ["close", "mkt:ret", "mkt:rf", "mkt:smb", "mkt:hml"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 22,
    "notes": (
        "JKP characteristic `iskew_ff3_21d` (HXZ: `Isff1`). Skewness of daily "
        "Fama-French 3-factor regression residuals over the trailing 21 trading "
        "days. JKP group: TRADING FRICTIONS; direction: -1; in-sample period: "
        "1925-2012; Bali, Engle and Murray (2016)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day skewness of Fama-French 3-factor residuals."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    smb = as_clean_float(panel["mkt:smb"])
    hml = as_clean_float(panel["mkt:hml"])
    return ts_resid_skew(excess_ret, [mkt_excess, smb, hml], window=21, min_periods=15)
