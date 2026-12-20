"""JKP zero_trades_252d: Number of zero trades with turnover as tiebreaker (12 months).

Reference:
    Liu, W. (2006). "A Liquidity-Augmented Capital Asset Pricing Model."
    Journal of Financial Economics, 82(3), 631-671.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div, ts_sum

__alpha_meta__ = {
    "id": "jkp_zero_trades_252d",
    "nickname": "Number of zero trades with turnover as tiebreaker (12 months)",
    "theme": ["liquidity", "microstructure"],
    "formula_latex": r"\left(\mathrm{NoZV}_{252d} + \frac{1/\mathrm{TUR}_{252d}}{480000}\right)\frac{252}{\mathrm{NoTD}_{252d}}",
    "columns_required": ["close", "volume", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 120,
    "notes": (
        "JKP characteristic `zero_trades_252d` (HXZ: `Lm12`). Liu (2006) "
        "standardized turnover-adjusted number of zero daily trading volume "
        "days over the prior 12 months (252 trading days). JKP group: TRADING "
        "FRICTIONS; direction: +1; in-sample period: 1963-2003; Liu (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 252-day turnover-adjusted zero-trading-day illiquidity measure."""
    vol = as_clean_float(panel["volume"])
    dolvol = vol * as_clean_float(panel["close"])
    turnover = safe_div(dolvol, panel["val:market_cap"], positive_denom=True)

    zero_day = (vol == 0.0).astype(float).where(vol.notna())
    valid_day = vol.notna().astype(float)

    nozv = ts_sum(zero_day, window=252, min_periods=120)
    notd = ts_sum(valid_day, window=252, min_periods=120)
    tur_sum = ts_sum(turnover, window=252, min_periods=120)

    deflator = pd.DataFrame(1.0 / 480000.0, index=vol.index, columns=vol.columns)
    tiebreaker = safe_div(deflator, tur_sum, positive_denom=True)
    tiebreaker = tiebreaker.where(tur_sum > 0.0, 0.0).where(tur_sum.notna() & nozv.notna())

    return as_clean_float(safe_div(nozv + tiebreaker, notd, positive_denom=True) * 252.0)
