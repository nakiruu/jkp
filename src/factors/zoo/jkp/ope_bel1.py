"""JKP ope_bel1: Operating profits-to-lagged book equity.

Reference:
    Fama, E. F., & French, K. R. (2015). "A Five-Factor Asset Pricing Model."
    Journal of Financial Economics, 116(1), 1-22.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_ope_bel1",
    "nickname": "Operating profits-to-lagged book equity",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{OPE}_{t}}{\mathrm{BE}_{t-252}}",
    "columns_required": ["fund:operating_profit", "fund:book_equity"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ope_bel1` (HXZ: `Ole`). Operating profit scaled by "
        "1-year lagged book equity (non-positive lagged book equity yields NaN). "
        "JKP group: Profitability; direction: +1; in-sample period: 1967-2016; "
        "lagged-denominator variant of Fama and French (2015)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating profit divided by 1-year lagged book equity."""
    return safe_div(
        panel["fund:operating_profit"],
        delay(panel["fund:book_equity"], 252),
        positive_denom=True,
    )
