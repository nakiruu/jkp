"""JKP opex_at: Operating leverage.

Reference:
    Novy-Marx, R. (2011). "Operating Leverage." Review of Finance, 15(1),
    103-134.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_opex_at",
    "nickname": "Operating leverage",
    "theme": ["quality", "leverage"],
    "formula_latex": r"\frac{\mathrm{COGS}_{t} + \mathrm{XSGA}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": ["fund:cogs", "fund:sga", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `opex_at` (HXZ: `Ol`). Operating costs (cost of "
        "goods sold plus selling, general and administrative expenses) scaled "
        "by total assets (non-positive assets yield NaN). JKP group: "
        "INTANGIBLES; direction: +1; in-sample period: 1963-2008; "
        "Novy-Marx (2011)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return operating expenses (COGS + SG&A) divided by total assets."""
    opex = as_clean_float(panel["fund:cogs"]) + as_clean_float(panel["fund:sga"])
    return safe_div(opex, panel["fund:total_assets"], positive_denom=True)
