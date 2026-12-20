"""JKP earnings_variability: Earnings variability.

Reference:
    Francis, J., LaFond, R., Olsson, P. M., & Schipper, K. (2004). "Costs of
    Equity and Earnings Attributes." Accounting Review, 79(4), 967-1010.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div, ts_std

__alpha_meta__ = {
    "id": "jkp_earnings_variability",
    "nickname": "Earnings variability",
    "theme": ["volatility", "quality"],
    "formula_latex": r"\frac{\mathrm{std}_{1260}(\mathrm{NI}_{t}/\mathrm{AT}_{t-252})}{\mathrm{std}_{1260}(\mathrm{OCF}_{t}/\mathrm{AT}_{t-252})}",
    "columns_required": ["fund:net_income", "fund:ocf", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 756,
    "notes": (
        "JKP characteristic `earnings_variability` (HXZ: `Esm`). Ratio of "
        "5-year rolling volatility of asset-scaled net income to 5-year "
        "rolling volatility of asset-scaled operating cash flow (non-positive "
        "lagged assets or cash-flow volatility yield NaN). JKP group: "
        "INTANGIBLES; direction: -1; in-sample period: 1975-2001; "
        "Francis et al. (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return ratio of rolling earnings volatility to rolling operating cash flow volatility."""
    at_lag = delay(panel["fund:total_assets"], 252)
    ni_scaled = safe_div(panel["fund:net_income"], at_lag, positive_denom=True)
    ocf_scaled = safe_div(panel["fund:ocf"], at_lag, positive_denom=True)
    ni_vol = ts_std(ni_scaled, window=1260, min_periods=504)
    ocf_vol = ts_std(ocf_scaled, window=1260, min_periods=504)
    return safe_div(ni_vol, ocf_vol, positive_denom=True)
