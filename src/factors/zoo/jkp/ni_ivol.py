"""JKP ni_ivol: Earnings volatility.

Reference:
    Francis, J., LaFond, R., Olsson, P. M., & Schipper, K. (2004). "Costs of
    Equity and Earnings Attributes." Accounting Review, 79(4), 967-1010.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div, ts_ar1

__alpha_meta__ = {
    "id": "jkp_ni_ivol",
    "nickname": "Earnings volatility",
    "theme": ["volatility", "quality"],
    "formula_latex": r"\hat{\sigma}_{\varepsilon}\!\left(\frac{\mathrm{NI}_{t}}{\mathrm{AT}_{t}}\right)",
    "columns_required": ["fund:net_income", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 756,
    "notes": (
        "JKP characteristic `ni_ivol` (HXZ: `Eprd`). Residual standard "
        "deviation from rolling 5-year (1260 trading days, min 504) AR(1) "
        "regression of net income scaled by total assets. JKP group: "
        "INTANGIBLES; direction: +1; in-sample period: 1975-2001; "
        "Francis et al. (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return rolling AR(1) residual volatility of asset-scaled earnings."""
    ni_at = safe_div(panel["fund:net_income"], panel["fund:total_assets"], positive_denom=True)
    _, resid_std = ts_ar1(ni_at, window=1260, min_periods=504, lag=252)
    return as_clean_float(resid_std)
