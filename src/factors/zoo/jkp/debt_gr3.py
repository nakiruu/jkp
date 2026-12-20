"""JKP debt_gr3: Growth in book debt (3 years).

Reference:
    Lyandres, E., Sun, L., & Zhang, L. (2008). "The New Issues Puzzle: Testing
    the Investment-Based Explanation." Review of Financial Studies, 21(6),
    2825-2855.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_debt_gr3",
    "nickname": "Growth in book debt (3 years)",
    "theme": ["leverage", "growth"],
    "formula_latex": r"\frac{\mathrm{DEBT}_{t} - \mathrm{DEBT}_{t-756}}{\mathrm{DEBT}_{t-756}}",
    "columns_required": ["fund:total_debt"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 757,
    "notes": (
        "JKP characteristic `debt_gr3` (HXZ: `Cdi`). Trailing 3-year (756 trading "
        "days) percentage growth in total book debt (non-positive lagged debt "
        "yields NaN). JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1970-2005; Lyandres, Sun and Zhang (2008)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 3-year percentage growth in total book debt."""
    return pct_change(panel["fund:total_debt"], 756, positive_denom=True)
