"""JKP eqnpo_me: Net payout yield.

Reference:
    Boudoukh, J., Michaely, R., Richardson, M., & Roberts, M. R. (2007). "On
    the Importance of Measuring Payout Yield: Implications for Empirical Asset
    Pricing." Journal of Finance, 62(2), 877-915.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_eqnpo_me",
    "nickname": "Net payout yield",
    "theme": ["value"],
    "formula_latex": r"\frac{\mathrm{DIV}_{t} + \mathrm{EQBB}_{t} - \mathrm{EQIS}_{t}}{\mathrm{ME}_{t}}",
    "columns_required": [
        "fund:dividends",
        "fund:share_repurchases",
        "fund:equity_issuance",
        "val:market_cap",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `eqnpo_me` (HXZ: `Nop`). Net equity payout "
        "(dividends plus share repurchases minus equity issuance) scaled by "
        "market equity (non-positive market equity yields NaN). JKP group: "
        "VALUE; direction: +1; in-sample period: 1984-2003; Boudoukh et al. "
        "(2007)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return net equity payout divided by market equity."""
    net_payout = (
        as_clean_float(panel["fund:dividends"])
        + as_clean_float(panel["fund:share_repurchases"])
        - as_clean_float(panel["fund:equity_issuance"])
    )
    return safe_div(net_payout, panel["val:market_cap"], positive_denom=True)
