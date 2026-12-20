"""JKP ocf_at_chg1: Change in operating cash flow to assets.

Reference:
    Bouchaud, J.-P., Krüger, P., Landier, A., & Thesmar, D. (2019). "Sticky
    Expectations and the Profitability Anomaly." Journal of Finance, 74(2),
    639-674.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import delta, safe_div

__alpha_meta__ = {
    "id": "jkp_ocf_at_chg1",
    "nickname": "Change in operating cash flow to assets",
    "theme": ["quality", "growth"],
    "formula_latex": r"\frac{\mathrm{OCF}_{t}}{\mathrm{AT}_{t}} - \frac{\mathrm{OCF}_{t-252}}{\mathrm{AT}_{t-252}}",
    "columns_required": ["fund:operating_cash_flow", "fund:total_assets"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `ocf_at_chg1` (HXZ: N/A). 1-year (252-day) change "
        "in operating cash flow-to-assets. JKP group: NEW; direction: +1; "
        "in-sample period: 1990-2015; Bouchaud, Krüger, Landier and Thesmar (2019)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year change in operating cash flow-to-assets."""
    ocf_at = safe_div(
        panel["fund:operating_cash_flow"],
        panel["fund:total_assets"],
        positive_denom=True,
    )
    return delta(ocf_at, 252)
