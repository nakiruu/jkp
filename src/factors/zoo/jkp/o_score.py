"""JKP o_score: Ohlson (1980) O-score.

Reference:
    Ohlson, J. A. (1980). "Financial Ratios and the Probabilistic Prediction of
    Bankruptcy." Journal of Accounting Research, 18(1), 109-131.
    Dichev, I. D. (1998). "Is the Risk of Bankruptcy a Systematic Risk?"
    Journal of Finance, 53(3), 1131-1147.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.factors.base import as_clean_float, delay, safe_div

__alpha_meta__ = {
    "id": "jkp_o_score",
    "nickname": "Ohlson O-score",
    "theme": ["quality", "leverage"],
    "formula_latex": r"O_{t} = -1.32 - 0.407\ln\mathrm{AT}_{t} + 6.03\frac{\mathrm{TL}_{t}}{\mathrm{AT}_{t}} - 1.43\frac{\mathrm{WC}_{t}}{\mathrm{AT}_{t}} + 0.0757\frac{\mathrm{CL}_{t}}{\mathrm{CA}_{t}} - 1.72\mathbf{1}_{\mathrm{TL}>\mathrm{AT}} - 2.37\frac{\mathrm{NI}_{t}}{\mathrm{AT}_{t}} - 1.83\frac{\mathrm{OCF}_{t}}{\mathrm{TL}_{t}} + 0.285\mathbf{1}_{\mathrm{NI}_{t}<0 \land \mathrm{NI}_{t-252}<0} - 0.521\frac{\mathrm{NI}_{t}-\mathrm{NI}_{t-252}}{|\mathrm{NI}_{t}|+|\mathrm{NI}_{t-252}|}",
    "columns_required": [
        "fund:total_assets",
        "fund:total_liabilities",
        "fund:current_assets",
        "fund:current_liabilities",
        "fund:net_income",
        "fund:operating_cash_flow",
    ],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `o_score` (HXZ: `O`). Ohlson (1980) bankruptcy "
        "distress score; higher values indicate higher distress probability. "
        "JKP group: Profitability; direction: -1; in-sample period: 1981-1995; "
        "Dichev (1998)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return Ohlson (1980) O-score."""
    at = as_clean_float(panel["fund:total_assets"])
    tl = as_clean_float(panel["fund:total_liabilities"])
    ca = as_clean_float(panel["fund:current_assets"])
    cl = as_clean_float(panel["fund:current_liabilities"])
    ni = as_clean_float(panel["fund:net_income"])
    ocf = as_clean_float(panel["fund:operating_cash_flow"])

    wc = ca - cl
    ni_l1 = delay(ni, 252)

    size = as_clean_float(np.log(at.where(at > 0.0)))
    tlta = safe_div(tl, at, positive_denom=True)
    wcta = safe_div(wc, at, positive_denom=True)
    clca = safe_div(cl, ca, positive_denom=True)
    oeneg = (tl > at).astype(np.float64).where(tl.notna() & at.notna())
    nita = safe_div(ni, at, positive_denom=True)
    futl = safe_div(ocf, tl, positive_denom=True)
    intwo = ((ni < 0.0) & (ni_l1 < 0.0)).astype(np.float64).where(ni.notna() & ni_l1.notna())
    chin = safe_div(ni - ni_l1, ni.abs() + ni_l1.abs(), positive_denom=True)

    o_score = (
        -1.32
        - 0.407 * size
        + 6.03 * tlta
        - 1.43 * wcta
        + 0.0757 * clca
        - 1.72 * oeneg
        - 2.37 * nita
        - 1.83 * futl
        + 0.285 * intwo
        - 0.521 * chin
    )
    return as_clean_float(o_score)
