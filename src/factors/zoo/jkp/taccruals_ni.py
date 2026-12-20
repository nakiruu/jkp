"""JKP taccruals_ni: Percent total accruals.

Reference:
    Hafzalla, N., Lundholm, R., & Van Winkle, E. M. (2011). "Percent Accruals."
    The Accounting Review, 86(1), 209-236.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delta, safe_div

__alpha_meta__ = {
    "id": "jkp_taccruals_ni",
    "nickname": "Percent total accruals",
    "theme": ["quality"],
    "formula_latex": (
        r"\frac{\Delta_{252}(\mathrm{AT}_{t} - \mathrm{CASH}_{t} + "
        r"\mathrm{STI}_{t} - \mathrm{LT}_{t} - \mathrm{PSTK}_{t})}{|\mathrm{NI}_{t}|}"
    ),
    "columns_required": [
        "fund:total_assets",
        "fund:cash",
        "fund:short_term_investments",
        "fund:total_liabilities",
        "fund:preferred_stock",
        "fund:net_income",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `taccruals_ni` (HXZ: `Pta`). Richardson et al. "
        "(2005) total accruals scaled by absolute net income (zero net income "
        "yields NaN). JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1989-2008; Hafzalla, Lundholm and Van Winkle (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year total accruals scaled by absolute net income."""
    net_noncash = (
        as_clean_float(panel["fund:total_assets"])
        - as_clean_float(panel["fund:cash"])
        + as_clean_float(panel["fund:short_term_investments"])
        - as_clean_float(panel["fund:total_liabilities"])
        - as_clean_float(panel["fund:preferred_stock"])
    )
    ni = as_clean_float(panel["fund:net_income"])
    return safe_div(delta(net_noncash, 252), ni.abs(), positive_denom=False)
