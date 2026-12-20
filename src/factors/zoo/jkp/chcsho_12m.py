"""JKP chcsho_12m: Net stock issues (12-month change in shares outstanding).

Reference:
    Pontiff, J., & Woodgate, A. (2008). "Share Issuance and Cross-Sectional
    Returns." Journal of Finance, 63(2), 921-945.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_chcsho_12m",
    "nickname": "Net stock issues",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{SHROUT}_{t} - \mathrm{SHROUT}_{t-252}}{\mathrm{SHROUT}_{t-252}}",
    "columns_required": ["val:shares_outstanding"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `chcsho_12m` (HXZ: `Nsi`). Trailing 12-month (252 "
        "trading days) percentage change in split-adjusted shares outstanding. "
        "JKP group: INVESTMENT; direction: -1; in-sample period: 1970-2003; "
        "Pontiff and Woodgate (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 12-month percentage change in shares outstanding."""
    return pct_change(panel["val:shares_outstanding"], 252, positive_denom=True)
