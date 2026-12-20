"""JKP z_score: Altman (1968) Z-score.

Reference:
    Altman, E. I. (1968). "Financial Ratios, Discriminant Analysis and the
    Prediction of Corporate Bankruptcy." Journal of Finance, 23(4), 589-609.
    Dichev, I. D. (1998). "Is the Risk of Bankruptcy a Systematic Risk?"
    Journal of Finance, 53(3), 1131-1147.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import as_clean_float, safe_div

__alpha_meta__ = {
    "id": "jkp_z_score",
    "nickname": "Altman Z-score",
    "theme": ["quality", "leverage"],
    "formula_latex": r"Z_{t} = 1.2\frac{\mathrm{WC}_{t}}{\mathrm{AT}_{t}} + 1.4\frac{\mathrm{RE}_{t}}{\mathrm{AT}_{t}} + 3.3\frac{\mathrm{EBIT}_{t}}{\mathrm{AT}_{t}} + 0.6\frac{\mathrm{ME}_{t}}{\mathrm{TL}_{t}} + 1.0\frac{\mathrm{SALE}_{t}}{\mathrm{AT}_{t}}",
    "columns_required": [
        "fund:current_assets",
        "fund:current_liabilities",
        "fund:total_assets",
        "fund:retained_earnings",
        "fund:ebit",
        "val:market_cap",
        "fund:total_liabilities",
        "fund:sales",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `z_score` (HXZ: `Z`). Altman (1968) solvency "
        "Z-score; higher values indicate lower bankruptcy risk. JKP group: "
        "Profitability; direction: +1; in-sample period: 1981-1995; Dichev (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return Altman (1968) Z-score."""
    ca = as_clean_float(panel["fund:current_assets"])
    cl = as_clean_float(panel["fund:current_liabilities"])
    at = as_clean_float(panel["fund:total_assets"])
    re = as_clean_float(panel["fund:retained_earnings"])
    ebit = as_clean_float(panel["fund:ebit"])
    me = as_clean_float(panel["val:market_cap"])
    tl = as_clean_float(panel["fund:total_liabilities"])
    sale = as_clean_float(panel["fund:sales"])

    wc = ca - cl
    z = (
        1.2 * safe_div(wc, at, positive_denom=True)
        + 1.4 * safe_div(re, at, positive_denom=True)
        + 3.3 * safe_div(ebit, at, positive_denom=True)
        + 0.6 * safe_div(me, tl, positive_denom=True)
        + 1.0 * safe_div(sale, at, positive_denom=True)
    )
    return as_clean_float(z)
