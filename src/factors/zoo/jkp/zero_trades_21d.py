"""JKP zero_trades_21d: Number of zero trades with turnover as tiebreaker (1 month).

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
    "id": "jkp_zero_trades_21d",
    "nickname": "Number of zero trades with turnover as tiebreaker (1 month)",
    "theme": ["liquidity", "microstructure"],
    "formula_latex": r"\left(\mathrm{NoZV}_{21d} + \frac{1/\mathrm{TUR}_{21d}}{480000}\right)\frac{21}{\mathrm{NoTD}_{21d}}",
    "columns_required": ["close", "volume", "val:market_cap"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 21,
    "min_warmup_bars": 15,
    "notes": (
        "JKP characteristic `zero_trades_21d` (HXZ: `Lm1`). Liu (2006) "
        "standardized turnover-adjusted number of zero daily trading volume "
        "days over the prior 1 month (21 trading days). JKP group: TRADING "
        "FRICTIONS; direction: +1; in-sample period: 1963-2003; Liu (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 21-day turnover-adjusted zero-trading-day illiquidity measure."""
    vol = as_clean_float(panel["volume"])
    dolvol = vol * as_clean_float(panel["close"])
    turnover = safe_div(dolvol, panel["val:market_cap"], positive_denom=True)

    zero_day = (vol == 0.0).astype(float).where(vol.notna())
    valid_day = vol.notna().astype(float)

    nozv = ts_sum(zero_day, window=21, min_periods=15)
    notd = ts_sum(valid_day, window=21, min_periods=15)
    tur_sum = ts_sum(turnover, window=21, min_periods=15)

    deflator = pd.DataFrame(1.0 / 480000.0, index=vol.index, columns=vol.columns)
    tiebreaker = safe_div(deflator, tur_sum, positive_denom=True)
    tiebreaker = tiebreaker.where(tur_sum > 0.0, 0.0).where(tur_sum.notna() & nozv.notna())

    return as_clean_float(safe_div(nozv + tiebreaker, notd, positive_denom=True) * 21.0)
