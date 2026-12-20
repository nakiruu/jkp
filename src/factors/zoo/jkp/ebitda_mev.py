"""JKP ebitda_mev: Ebitda-to-market enterprise value.

Reference:
    Loughran, T., & Wellman, J. W. (2011). "New Evidence on the Relation
    between the Enterprise Multiple and Average Stock Returns." Journal of
    Financial and Quantitative Analysis, 46(6), 1629-1650.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_ebitda_mev",
    "nickname": "Ebitda-to-market enterprise value",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{EBITDA}_{t}}{\mathrm{ME}_{t} + \mathrm{DEBT}_{t} - \mathrm{CASH}_{t}}",
    "columns_required": ["fund:ebitda", "val:market_cap", "fund:total_debt", "fund:cash"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `ebitda_mev` (HXZ: `Em`). EBITDA scaled by market "
        "enterprise value (ME + total debt - cash; non-positive MEV yields "
        "NaN). JKP group: VALUE; direction: +1; in-sample period: 1963-2009; "
        "Loughran and Wellman (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return EBITDA divided by market enterprise value."""
    mev = (
        as_clean_float(panel["val:market_cap"])
        + as_clean_float(panel["fund:total_debt"])
        - as_clean_float(panel["fund:cash"])
    )
    return safe_div(panel["fund:ebitda"], mev, positive_denom=True)
