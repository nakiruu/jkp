"""JKP saleq_gr1: Sales growth (1 quarter, YoY).

Reference:
    Hou, K., Xue, C., & Zhang, L. (2020). "Replicating Anomalies." Review of
    Financial Studies, 33(5), 2019-2133.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import pct_change

__alpha_meta__ = {
    "id": "jkp_saleq_gr1",
    "nickname": "Sales growth (1 quarter)",
    "theme": ["growth"],
    "formula_latex": r"\frac{\mathrm{SALEQ}_{t} - \mathrm{SALEQ}_{t-252}}{\mathrm{SALEQ}_{t-252}}",
    "columns_required": ["fund:sales_q"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 63,
    "min_warmup_bars": 253,
    "notes": (
        "JKP characteristic `saleq_gr1` (HXZ: `Sgq`). Year-over-year (252-day) "
        "percentage growth in quarterly sales (non-positive lagged sales yield "
        "NaN). JKP group: Profitability; direction: -1; in-sample period: "
        "1967-2016; Hou, Xue and Zhang (2020)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 1-year percentage growth in quarterly sales."""
    return pct_change(panel["fund:sales_q"], 252, positive_denom=True)
