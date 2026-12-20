"""JKP ival_me: Intrinsic value-to-market.

Reference:
    Frankel, R., & Lee, C. M. C. (1998). "Accounting Valuation, Market
    Expectation, and Cross-Sectional Stock Returns." Journal of Accounting and
    Economics, 25(3), 283-319.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_ival_me",
    "nickname": "Intrinsic value-to-market",
    "theme": ["value"],
    "formula_latex": (
        r"\frac{\mathrm{BE}_{t} + \frac{\mathrm{ROE}_{t} - r}{1 + r}\mathrm{BE}_{t}"
        r" + \frac{\mathrm{ROE}_{t} - r}{(1 + r)r}\mathrm{BE}_{t+1}}{\mathrm{ME}_{t}}"
    ),
    "columns_required": [
        "fund:book_equity",
        "fund:net_income",
        "fund:dividends",
        "val:market_cap",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ival_me` (HXZ: `Vhp`). Historical-ROE two-period "
        "residual income intrinsic value (cost of equity r = 12%, payout ratio "
        "clipped to [0, 1]) scaled by market equity. JKP group: VALUE; "
        "direction: +1; in-sample period: 1975-1993; Frankel and Lee (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return Frankel-Lee (1998) historical-ROE intrinsic value divided by market equity."""
    r = 0.12
    be = as_clean_float(panel["fund:book_equity"])
    ni = as_clean_float(panel["fund:net_income"])
    div = as_clean_float(panel["fund:dividends"])
    me = as_clean_float(panel["val:market_cap"])

    be_pos = be.where(be > 0)
    avg_be = 0.5 * (be + delay(be, 252))
    roe = safe_div(ni, avg_be, positive_denom=True)

    payout = (
        safe_div(div, ni, positive_denom=True)
        .clip(lower=0.0, upper=1.0)
        .where(ni > 0, 0.0)
        .where(div.notna() & ni.notna())
    )
    be_1 = be_pos * (1.0 + roe * (1.0 - payout))

    v_h = (
        be_pos
        + ((roe - r) / (1.0 + r)) * be_pos
        + ((roe - r) / ((1.0 + r) * r)) * be_1
    )
    return safe_div(v_h, me, positive_denom=True)
