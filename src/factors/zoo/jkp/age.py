"""JKP age: Firm age in months (direct scrape, no math).

Reference:
    Jiang, G., Lee, C. M. C., & Zhang, Y. (2005). "Information Uncertainty and
    Expected Returns." Review of Accounting Studies, 10(2-3), 185-221.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float

__alpha_meta__ = {
    "id": "jkp_age",
    "nickname": "Firm age",
    "theme": ["quality"],
    "formula_latex": r"\mathrm{AGE}_{t}",
    "columns_required": ["fund:firm_age"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `age` (HXZ: `Age`). Direct scrape of firm age in "
        "months with no arithmetic transformation. JKP group: INTANGIBLES; "
        "direction: -1 (younger firms earn higher expected returns in the "
        "original study); in-sample period: 1965-2001; Jiang, Lee and Zhang (2005)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return raw firm age directly from the fundamental panel."""
    return as_clean_float(panel["fund:firm_age"])
