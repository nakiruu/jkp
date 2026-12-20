"""JKP ocfq_saleq_std: Cash flow volatility.

Reference:
    Huang, A. G. (2009). "The Cross Section of Cashflow Volatility and
    Expected Stock Returns." Journal of Empirical Finance, 16(3), 409-429.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div, ts_std

__alpha_meta__ = {
    "id": "jkp_ocfq_saleq_std",
    "nickname": "Cash flow volatility",
    "theme": ["volatility", "quality"],
    "formula_latex": r"\mathrm{std}_{1008}\!\left(\frac{\mathrm{OCFQ}_{t}}{\mathrm{SALEQ}_{t}}\right)",
    "columns_required": ["fund:ocf_q", "fund:revenue_q"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 504,
    "notes": (
        "JKP characteristic `ocfq_saleq_std` (HXZ: `Vcf`). Rolling 16-quarter "
        "(1008 trading days, min 504) standard deviation of quarterly operating "
        "cash flow-to-sales ratio. JKP group: INTANGIBLES; direction: -1; "
        "in-sample period: 1980-2004; Huang (2009)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return 4-year rolling standard deviation of quarterly OCF-to-sales."""
    ocf_sale = safe_div(panel["fund:ocf_q"], panel["fund:revenue_q"], positive_denom=True)
    return ts_std(ocf_sale, window=1008, min_periods=504)
