"""JKP resff3_12_1: Residual momentum t-12 to t-1.

Reference:
    Blitz, D., Huij, J., & Martens, M. (2011). "Residual Momentum." Journal of
    Empirical Finance, 18(3), 506-521.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, simple_ret, ts_resid_cumret

__alpha_meta__ = {
    "id": "jkp_resff3_12_1",
    "nickname": "Residual momentum t-12 to t-1",
    "theme": ["momentum"],
    "formula_latex": r"\frac{\sum_{s=21}^{251} \hat{\varepsilon}_{i,t-s}}{\sigma(\hat{\varepsilon}_{i,t-251:t-21})}",
    "columns_required": ["close", "mkt:ret", "mkt:rf", "mkt:smb", "mkt:hml"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `resff3_12_1` (HXZ: `e11`). Fama-French 3-factor "
        "residual momentum from t-12 months (252 trading days) to t-1 month "
        "(21 trading days). JKP group: Momentum; direction: +1; in-sample "
        "period: 1930-2009; Blitz, Huij and Martens (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 12-to-1-month FF3 residual momentum."""
    rf = as_clean_float(panel["mkt:rf"])
    excess_ret = simple_ret(panel["close"]) - rf
    mkt_excess = as_clean_float(panel["mkt:ret"]) - rf
    smb = as_clean_float(panel["mkt:smb"])
    hml = as_clean_float(panel["mkt:hml"])
    return ts_resid_cumret(
        excess_ret,
        [mkt_excess, smb, hml],
        window=252,
        skip=21,
        min_periods=120,
        standardize=True,
    )
