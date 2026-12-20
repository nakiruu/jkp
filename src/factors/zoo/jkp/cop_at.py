"""JKP cop_at: Cash-based operating profits-to-book assets.

Reference:
    Ball, R., Gerakos, J., Linnainmaa, J. T., & Nikolaev, V. (2016).
    "Accruals, Cash Flows, and Operating Profitability in the Cross Section of
    Stock Returns." Journal of Financial Economics, 121(1), 28-45.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_cop_at",
    "nickname": "Cash-based operating profits-to-book assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{OP}_{t} - (\mathrm{NI}_{t} - \mathrm{OCF}_{t})}{\mathrm{AT}_{t}}",
    "columns_required": [
        "fund:operating_profit",
        "fund:net_income",
        "fund:operating_cash_flow",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `cop_at` (HXZ: `Cop`). Cash-based operating profit "
        "(operating profit minus accruals NI - OCF) scaled by total assets "
        "(non-positive assets yield NaN). JKP group: Profitability; direction: "
        "+1; in-sample period: 1967-2016; Ball et al. (2016)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return cash-based operating profit divided by total assets."""
    cop = (
        as_clean_float(panel["fund:operating_profit"])
        - (as_clean_float(panel["fund:net_income"]) - as_clean_float(panel["fund:operating_cash_flow"]))
    )
    return safe_div(cop, panel["fund:total_assets"], positive_denom=True)
