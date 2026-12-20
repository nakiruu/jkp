"""JKP rd_sale: R&D-to-sales.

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
    "id": "jkp_rd_sale",
    "nickname": "R&D-to-sales",
    "theme": ["growth", "quality"],
    "formula_latex": r"\frac{\mathrm{XRD}_{t}}{\mathrm{SALE}_{t}}",
    "columns_required": ["fund:rd_expense", "fund:revenue"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `rd_sale` (HXZ: `Rds`). Research and development "
        "expense scaled by revenue (non-positive revenue yields NaN). "
        "JKP group: INTANGIBLES; direction: +1; in-sample period: 1975-1995; "
        "Chan, Lakonishok and Sougiannis (2001)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return R&D expense divided by revenue."""
    return safe_div(panel["fund:rd_expense"], panel["fund:revenue"], positive_denom=True)
