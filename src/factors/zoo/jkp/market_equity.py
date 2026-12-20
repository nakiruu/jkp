"""JKP market_equity: Market Equity / Size (direct scrape, no math).

Reference:
    Banz, R. W. (1981). "The Relationship Between Return and Market Value of
    Common Stocks." Journal of Financial Economics, 9(1), 3-18.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float

__alpha_meta__ = {
    "id": "jkp_market_equity",
    "nickname": "Market Equity",
    "theme": ["liquidity"],
    "formula_latex": r"\mathrm{ME}_{t}",
    "columns_required": ["val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `market_equity` (HXZ: `Me`). Direct scrape of "
        "market capitalization (size) with no arithmetic transformation. "
        "JKP group: TRADING FRICTIONS; direction: -1 (smaller firms earn "
        "higher expected returns); in-sample period: 1926-1975; Banz (1981)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return raw market equity directly from the valuation panel."""
    return as_clean_float(panel["val:market_cap"])
