"""JKP emp_gr1: Hiring rate.

Reference:
    Belo, F., Lin, X., & Bazdresch, S. (2014). "Labor Hiring, Investment, and
    Stock Return Predictability in the Cross Section." Journal of Political
    Economy, 122(1), 129-177.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_emp_gr1",
    "nickname": "Hiring rate",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{EMP}_{t} - \mathrm{EMP}_{t-252}}{0.5(\mathrm{EMP}_{t} + \mathrm{EMP}_{t-252})}",
    "columns_required": ["fund:employees"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `emp_gr1` (HXZ: `Hn`). Annual employee hiring rate "
        "measured as 1-year change in employees scaled by average employees "
        "over the year (non-positive average yields NaN). JKP group: "
        "INTANGIBLES; direction: -1; in-sample period: 1965-2010; "
        "Belo, Lin and Bazdresch (2014)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year symmetric employee growth (hiring rate)."""
    emp = as_clean_float(panel["fund:employees"])
    emp_lag = delay(emp, 252)
    avg_emp = 0.5 * (emp + emp_lag)
    return safe_div(emp - emp_lag, avg_emp, positive_denom=True)
