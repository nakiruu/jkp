"""JKP capex_abn: Abnormal corporate investment.

Reference:
    Titman, S., Wei, K. C. J., & Xie, F. (2004). "Capital Investments and Stock
    Returns." Journal of Financial and Quantitative Analysis, 39(4), 677-700.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delay, safe_div

__alpha_meta__ = {
    "id": "jkp_capex_abn",
    "nickname": "Abnormal corporate investment",
    "theme": ["growth"],
    "formula_latex": (
        r"\frac{\mathrm{CE}_{t}}{\frac{1}{3}(\mathrm{CE}_{t-252}"
        r" + \mathrm{CE}_{t-504} + \mathrm{CE}_{t-756})} - 1,"
        r"\quad \mathrm{CE}_{t} = \frac{\mathrm{CAPX}_{t}}{\mathrm{SALE}_{t}}"
    ),
    "columns_required": ["fund:capex", "fund:revenue"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 757,
    "notes": (
        "JKP characteristic `capex_abn` (HXZ: `Aci`). Capital expenditure scaled "
        "by sales relative to its trailing 3-year average (252, 504, 756 trading "
        "days). JKP group: INVESTMENT; direction: -1; in-sample period: "
        "1973-1996; Titman, Wei and Xie (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return abnormal corporate investment relative to trailing 3-year average."""
    capx_sale = safe_div(panel["fund:capex"], panel["fund:revenue"], positive_denom=True)
    avg_lag = (delay(capx_sale, 252) + delay(capx_sale, 504) + delay(capx_sale, 756)) / 3.0
    return safe_div(capx_sale, avg_lag, positive_denom=True) - 1.0
