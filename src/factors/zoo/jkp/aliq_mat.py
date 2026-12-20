"""JKP aliq_mat: Liquidity of market assets.

Reference:
    Ortiz-Molina, H., & Phillips, G. M. (2014). "Real Asset Illiquidity and
    the Cost of Capital." Journal of Financial and Quantitative Analysis,
    49(1), 1-32.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_aliq_mat",
    "nickname": "Liquidity of market assets",
    "theme": ["liquidity", "quality"],
    "formula_latex": r"\frac{\mathrm{CASH}_{t} + 0.75(\mathrm{ACT}_{t} - \mathrm{CASH}_{t}) + 0.5\,\mathrm{PPENT}_{t}}{\mathrm{AT}_{t-252} + \mathrm{ME}_{t-252} - \mathrm{BE}_{t-252}}",
    "columns_required": [
        "fund:cash",
        "fund:current_assets",
        "fund:ppe_net",
        "fund:total_assets",
        "fund:book_equity",
        "val:market_cap",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `aliq_mat` (HXZ: `Alm`). Liquidity-weighted assets "
        "(cash plus 0.75 non-cash current assets plus 0.5 net PPE) scaled by "
        "lagged market value of assets (AT + ME - BE; non-positive denominator "
        "yields NaN). JKP group: INTANGIBLES; direction: -1; in-sample period: "
        "1984-2006; Ortiz-Molina and Phillips (2014)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return liquidity-weighted assets divided by lagged market value of assets."""
    cash = as_clean_float(panel["fund:cash"])
    act = as_clean_float(panel["fund:current_assets"])
    ppent = as_clean_float(panel["fund:ppe_net"])
    at = as_clean_float(panel["fund:total_assets"])
    me = as_clean_float(panel["val:market_cap"])
    be = as_clean_float(panel["fund:book_equity"])

    liquid_assets = cash + 0.75 * (act - cash) + 0.5 * ppent
    market_assets_lag = delay(at + me - be, 252)
    return safe_div(liquid_assets, market_assets_lag, positive_denom=True)
