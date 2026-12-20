"""JKP op_atl1: Operating profits-to-lagged book assets.

Reference:
    Ball, R., Gerakos, J., Linnainmaa, J. T., & Nikolaev, V. (2016).
    "Accruals, Cash Flows, and Operating Profitability in the Cross Section of
    Stock Returns." Journal of Financial Economics, 121(1), 28-45.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_op_atl1",
    "nickname": "Operating profits-to-lagged book assets",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{OP}_{t}}{\mathrm{AT}_{t-252}}",
    "columns_required": ["fund:operating_profit", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `op_atl1` (HXZ: `Ola`). Operating profit scaled by "
        "1-year lagged total assets (non-positive lagged assets yield NaN). "
        "JKP group: Profitability; direction: +1; in-sample period: 1963-2014; "
        "Ball et al. (2016)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating profit divided by 1-year lagged total assets."""
    return safe_div(
        panel["fund:operating_profit"],
        delay(panel["fund:total_assets"], 252),
        positive_denom=True,
    )
