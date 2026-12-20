"""JKP capx_gr3: CAPEX growth (3 years).

Reference:
    Anderson, C. W., & Garcia-Feijoo, L. (2006). "Empirical Evidence on Capital
    Investment, Growth Options, and Security Returns." Journal of Finance,
    61(1), 171-194.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_capx_gr3",
    "nickname": "CAPEX growth (3 years)",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{CAPX}_{t} - \mathrm{CAPX}_{t-756}}{\mathrm{CAPX}_{t-756}}",
    "columns_required": ["fund:capex"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 757,
    "notes": (
        "JKP characteristic `capx_gr3` (HXZ: `3Ig`). Trailing 3-year (756 trading "
        "days) percentage growth in capital expenditure (non-positive lagged "
        "CAPEX yields NaN). JKP group: INVESTMENT; direction: -1; in-sample "
        "period: 1976-1998; Anderson and Garcia-Feijoo (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 3-year percentage growth in capital expenditure."""
    return pct_change(panel["fund:capex"], 756, positive_denom=True)
