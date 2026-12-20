"""JKP prc: Price per share (direct scrape, no math).

Reference:
    Miller, M. H., & Scholes, M. S. (1982). "Dividends and Taxes: Some Empirical
    Evidence." Journal of Political Economy, 90(6), 1118-1141.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float

__alpha_meta__ = {
    "id": "jkp_prc",
    "nickname": "Price per share",
    "theme": ["microstructure", "liquidity"],
    "formula_latex": r"\mathrm{PRC}_{t}",
    "columns_required": ["close"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `prc` (HXZ: `Pps`). Direct scrape of share price "
        "with no arithmetic transformation. JKP group: TRADING FRICTIONS; "
        "direction: -1 (lower-priced stocks earn higher expected returns); "
        "in-sample period: 1940-1978; Miller and Scholes (1982)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return raw share price directly from the panel."""
    return as_clean_float(panel["close"])
