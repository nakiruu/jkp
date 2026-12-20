"""JKP ni_be: Return on equity (Annual net income-to-book equity).

Reference:
    Haugen, R. A., & Baker, N. L. (1996). "Commonality in the Determinants of
    Expected Stock Returns." Journal of Financial Economics, 41(3), 401-439.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_ni_be",
    "nickname": "Return on equity",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{NI}_{t}}{\mathrm{BE}_{t}}",
    "columns_required": ["fund:net_income", "fund:book_equity"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `ni_be` (HXZ: N/A). Annual net income scaled by "
        "book equity (non-positive book equity yields NaN). JKP group: NEW; "
        "direction: +1; in-sample period: 1979-1993; Haugen and Baker (1996)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return annual net income divided by book equity."""
    return safe_div(panel["fund:net_income"], panel["fund:book_equity"], positive_denom=True)
