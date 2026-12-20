"""JKP netis_at: Net total external financing scaled by total assets.

Reference:
    Bradshaw, M. T., Richardson, S. A., & Sloan, R. G. (2006). "The Relation
    Between Corporate Financing Activities, Analysts' Forecasts and Stock
    Returns." Journal of Accounting and Economics, 42(1-2), 53-85.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_netis_at",
    "nickname": "Net total issuance",
    "theme": ["growth", "leverage"],
    "formula_latex": (
        r"\frac{(\mathrm{SSTK}_{t} - \mathrm{PRSTKC}_{t} - \mathrm{DV}_{t}) + "
        r"(\mathrm{DLTIS}_{t} - \mathrm{DLTR}_{t})}{\mathrm{AT}_{t}}"
    ),
    "columns_required": [
        "fund:equity_issuance",
        "fund:equity_repurchase",
        "fund:dividends",
        "fund:debt_issuance",
        "fund:debt_reduction",
        "fund:total_assets",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `netis_at` (HXZ: `Nxf`). Net external financing "
        "(net equity issuance plus net debt issuance) scaled by total assets. "
        "JKP group: INVESTMENT; direction: -1; in-sample period: 1971-2000; "
        "Bradshaw, Richardson and Sloan (2006)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return net total external issuance (equity + debt) scaled by total assets."""
    eq_netis = (
        as_clean_float(panel["fund:equity_issuance"])
        - as_clean_float(panel["fund:equity_repurchase"])
        - as_clean_float(panel["fund:dividends"])
    )
    db_netis = as_clean_float(panel["fund:debt_issuance"]) - as_clean_float(
        panel["fund:debt_reduction"]
    )
    return safe_div(eq_netis + db_netis, panel["fund:total_assets"], positive_denom=True)
