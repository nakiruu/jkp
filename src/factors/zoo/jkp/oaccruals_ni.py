"""JKP oaccruals_ni: Percent operating accruals.

Reference:
    Hafzalla, N., Lundholm, R., & Van Winkle, E. M. (2011). "Percent Accruals."
    The Accounting Review, 86(1), 209-236.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_oaccruals_ni",
    "nickname": "Percent operating accruals",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{NI}_{t} - \mathrm{OCF}_{t}}{|\mathrm{NI}_{t}|}",
    "columns_required": ["fund:net_income", "fund:operating_cash_flow"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `oaccruals_ni` (HXZ: `Poa`). Operating accruals "
        "(net income minus operating cash flow) scaled by absolute net income "
        "(zero net income yields NaN). JKP group: INVESTMENT; direction: -1; "
        "in-sample period: 1989-2008; Hafzalla, Lundholm and Van Winkle (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating accruals scaled by absolute net income."""
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])
    return safe_div(ni - ocf, ni.abs(), positive_denom=False)
