"""JKP pi_nix: Taxable income-to-book income.

Reference:
    Lev, B., & Nissim, D. (2004). "Taxable Income, Future Earnings, and Equity
    Values." The Accounting Review, 79(4), 1039-1074.
    Jensen, T. I., Kelly, B., & Pedersen, L. H. (2023). "Is There a Replication
    Crisis in Finance?" Journal of Finance, 78(5), 2465-2518.
"""

from __future__ import annotations

import pandas as pd

from src.factors.base import safe_div

__alpha_meta__ = {
    "id": "jkp_pi_nix",
    "nickname": "Taxable income-to-book income",
    "theme": ["quality"],
    "formula_latex": r"\frac{\mathrm{PI}_{t}}{\mathrm{NI}_{t}}",
    "columns_required": ["fund:pretax_income", "fund:net_income"],
    "universe": ["equity_us", "equity_cn", "equity_hk", "equity_in", "equity_kr"],
    "frequency": ["1d"],
    "decay_horizon": 252,
    "min_warmup_bars": 1,
    "notes": (
        "JKP characteristic `pi_nix` (HXZ: `Tbi`). Pretax (taxable) income "
        "scaled by book net income (non-positive net income yields NaN). JKP "
        "group: Profitability; direction: +1; in-sample period: 1973-2000; "
        "Lev and Nissim (2004)."
    ),
}


def compute(panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return pretax income divided by net income."""
    return safe_div(panel["fund:pretax_income"], panel["fund:net_income"], positive_denom=True)
