"""JKP rd_me: R&D-to-market.

Reference:
    Chan, L. K. C., Lakonishok, J., & Sougiannis, T. (2001). "The Stock Market
    Valuation of Research and Development Expenditures." Journal of Finance,
    56(6), 2431-2456.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_rd_me",
    "nickname": "R&D-to-market",
    "theme": ["value", "growth"],
    "formula_latex": r"\frac{\mathrm{XRD}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": ["fund:rd_expense", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `rd_me` (HXZ: `Rdm`). Research and development "
        "expense scaled by market equity (non-positive market equity yields "
        "NaN). JKP group: INTANGIBLES; direction: +1; in-sample period: "
        "1975-1995; Chan, Lakonishok and Sougiannis (2001)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return R&D expense divided by market equity."""
    return safe_div(panel["fund:rd_expense"], panel["val:market_cap"], positive_denom=True)
