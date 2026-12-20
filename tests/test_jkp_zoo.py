"""Tests for the JKP factor zoo (discovery, metadata, purity, compute)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.factors.registry import Registry, RegistryError

ZOO_JKP_DIR = Path(__file__).resolve().parents[1] / "src" / "factors" / "zoo" / "jkp"
ALLOWED_IMPORT_ROOTS = {"__future__", "numpy", "pandas", "scipy", "src"}

EXPECTED_FACTORS = [
    "jkp_age",
    "jkp_aliq_at",
    "jkp_aliq_mat",
    "jkp_ami_126d",
    "jkp_at_be",
    "jkp_at_gr1",
    "jkp_at_me",
    "jkp_at_turnover",
    "jkp_be_gr1a",
    "jkp_be_me",
    "jkp_beta_60m",
    "jkp_beta_dimson_21d",
    "jkp_betabab_1260d",
    "jkp_betadown_252d",
    "jkp_bev_mev",
    "jkp_bidaskhl_21d",
    "jkp_capex_abn",
    "jkp_capx_gr1",
    "jkp_capx_gr2",
    "jkp_capx_gr3",
    "jkp_cash_at",
    "jkp_chcsho_12m",
    "jkp_coa_gr1a",
    "jkp_col_gr1a",
    "jkp_cop_at",
    "jkp_cop_atl1",
    "jkp_corr_1260d",
    "jkp_coskew_21d",
    "jkp_cowc_gr1a",
    "jkp_dbnetis_at",
    "jkp_debt_gr3",
    "jkp_debt_me",
    "jkp_dgp_dsale",
    "jkp_div12m_me",
    "jkp_dolvol_126d",
    "jkp_dolvol_var_126d",
    "jkp_dsale_dinv",
    "jkp_dsale_drec",
    "jkp_dsale_dsga",
    "jkp_earnings_variability",
    "jkp_ebit_bev",
    "jkp_ebit_sale",
    "jkp_ebitda_mev",
    "jkp_emp_gr1",
    "jkp_eq_dur",
    "jkp_eqnetis_at",
    "jkp_eqnpo_12m",
    "jkp_eqnpo_me",
    "jkp_eqpo_me",
    "jkp_f_score",
    "jkp_fcf_me",
    "jkp_fnl_gr1a",
    "jkp_gp_at",
    "jkp_gp_atl1",
    "jkp_inv_gr1",
    "jkp_inv_gr1a",
    "jkp_iskew_capm_21d",
    "jkp_iskew_ff3_21d",
    "jkp_iskew_hxz4_21d",
    "jkp_ival_me",
    "jkp_ivol_capm_21d",
    "jkp_ivol_capm_252d",
    "jkp_ivol_ff3_21d",
    "jkp_ivol_hxz4_21d",
    "jkp_kz_index",
    "jkp_lnoa_gr1a",
    "jkp_lti_gr1a",
    "jkp_market_equity",
    "jkp_mispricing_mgmt",
    "jkp_mispricing_perf",
    "jkp_ncoa_gr1a",
    "jkp_ncol_gr1a",
    "jkp_netdebt_me",
    "jkp_netis_at",
    "jkp_nfna_gr1a",
    "jkp_ni_ar1",
    "jkp_ni_be",
    "jkp_ni_inc8q",
    "jkp_ni_ivol",
    "jkp_ni_me",
    "jkp_niq_at",
    "jkp_niq_at_chg1",
    "jkp_niq_be",
    "jkp_niq_be_chg1",
    "jkp_niq_su",
    "jkp_nncoa_gr1a",
    "jkp_noa_at",
    "jkp_noa_gr1a",
    "jkp_o_score",
    "jkp_oaccruals_at",
    "jkp_oaccruals_ni",
    "jkp_ocf_at",
    "jkp_ocf_at_chg1",
    "jkp_ocf_me",
    "jkp_ocfq_saleq_std",
    "jkp_op_at",
    "jkp_op_atl1",
    "jkp_ope_be",
    "jkp_ope_bel1",
    "jkp_opex_at",
    "jkp_pi_nix",
    "jkp_ppeinv_gr1a",
    "jkp_prc",
    "jkp_prc_highprc_252d",
    "jkp_qmj",
    "jkp_qmj_growth",
    "jkp_qmj_prof",
    "jkp_qmj_safety",
    "jkp_rd5_at",
    "jkp_rd_me",
    "jkp_rd_sale",
    "jkp_resff3_12_1",
    "jkp_resff3_6_1",
    "jkp_ret_12_1",
    "jkp_ret_12_7",
    "jkp_ret_1_0",
    "jkp_ret_3_1",
    "jkp_ret_60_12",
    "jkp_ret_6_1",
    "jkp_ret_9_1",
    "jkp_rmax1_21d",
    "jkp_rmax5_21d",
    "jkp_rmax5_rvol_21d",
    "jkp_rskew_21d",
    "jkp_rvol_21d",
    "jkp_sale_bev",
    "jkp_sale_emp_gr1",
    "jkp_sale_gr1",
    "jkp_sale_gr3",
    "jkp_sale_me",
    "jkp_saleq_gr1",
    "jkp_saleq_su",
    "jkp_seas_11_15an",
    "jkp_seas_11_15na",
    "jkp_seas_16_20an",
    "jkp_seas_16_20na",
    "jkp_seas_1_1an",
    "jkp_seas_1_1na",
    "jkp_seas_2_5an",
    "jkp_seas_2_5na",
    "jkp_seas_6_10an",
    "jkp_seas_6_10na",
    "jkp_sti_gr1a",
    "jkp_taccruals_at",
    "jkp_taccruals_ni",
    "jkp_tangibility",
    "jkp_tax_gr1a",
    "jkp_turnover_126d",
    "jkp_turnover_var_126d",
    "jkp_z_score",
    "jkp_zero_trades_126d",
    "jkp_zero_trades_21d",
    "jkp_zero_trades_252d",
]

LONG_SEASONALITY_FACTORS = [
    "jkp_seas_6_10an",
    "jkp_seas_6_10na",
    "jkp_seas_11_15an",
    "jkp_seas_11_15na",
    "jkp_seas_16_20an",
    "jkp_seas_16_20na",
]


def _sample_panel(n_rows: int = 25) -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2024-01-02", periods=n_rows, freq="B")
    cols = ["AAPL", "MSFT", "TSLA"]

    close_vals = np.column_stack(
        [
            np.linspace(100.0, 124.0, n_rows),
            np.linspace(200.0, 224.0, n_rows),
            np.linspace(50.0, 74.0, n_rows),
        ]
    )
    close = pd.DataFrame(close_vals, index=idx, columns=cols)
    close.iloc[0, 2] = np.nan
    close.iloc[1, 1] = np.inf

    market_cap = pd.DataFrame(
        [[1000.0, 2000.0, 0.0]] * n_rows,
        index=idx,
        columns=cols,
    )
    market_cap.iloc[2, 1] = -50.0

    total_assets = pd.DataFrame(
        [[500.0, 1000.0, 0.0]] * n_rows,
        index=idx,
        columns=cols,
    )
    total_assets.iloc[2, 1] = -10.0

    return {
        "close": close,
        "val:market_cap": market_cap,
        "fund:firm_age": pd.DataFrame([[500.0, 450.0, 160.0]] * n_rows, index=idx, columns=cols),
        "fund:book_equity": pd.DataFrame([[250.0, 600.0, 100.0]] * n_rows, index=idx, columns=cols),
        "fund:net_income": pd.DataFrame([[50.0, 100.0, -20.0]] * n_rows, index=idx, columns=cols),
        "fund:gross_profit": pd.DataFrame([[200.0, 400.0, 80.0]] * n_rows, index=idx, columns=cols),
        "fund:cash": pd.DataFrame([[100.0, 150.0, 30.0]] * n_rows, index=idx, columns=cols),
        "fund:total_assets": total_assets,
    }


@pytest.fixture(scope="module")
def registry() -> Registry:
    return Registry()


@pytest.fixture(scope="module")
def synthetic_panel(registry: Registry) -> dict[str, pd.DataFrame]:
    """Multi-asset synthetic panel covering every required column across all 153 factors."""
    n_rows = 1400
    rng = np.random.default_rng(42)
    idx = pd.date_range("2015-01-02", periods=n_rows, freq="B")
    cols = ["AAPL", "MSFT", "GOOG", "EDGE_ZERO", "EDGE_NEG"]

    rets = rng.normal(0.0004, 0.015, size=(n_rows, len(cols)))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=cols)
    high = close * (1.0 + rng.uniform(0.005, 0.03, size=close.shape))
    low = close * (1.0 - rng.uniform(0.005, 0.03, size=close.shape))
    volume = pd.DataFrame(rng.uniform(1e5, 5e6, size=close.shape), index=idx, columns=cols)
    volume.iloc[10:15, 3] = 0.0

    def _mkt_df(mean: float, std: float) -> pd.DataFrame:
        series = rng.normal(mean, std, size=(n_rows, 1))
        return pd.DataFrame(np.repeat(series, len(cols), axis=1), index=idx, columns=cols)

    panel: dict[str, pd.DataFrame] = {
        "close": close,
        "high": high,
        "low": low,
        "volume": volume,
        "mkt:ret": _mkt_df(0.0004, 0.01),
        "mkt:rf": _mkt_df(0.0001, 0.00005),
        "mkt:smb": _mkt_df(0.0001, 0.005),
        "mkt:hml": _mkt_df(0.0001, 0.005),
        "mkt:me": _mkt_df(0.0001, 0.005),
        "mkt:ia": _mkt_df(0.0001, 0.005),
        "mkt:roe": _mkt_df(0.0001, 0.005),
    }

    all_cols = sorted(
        {c for aid in registry.list(zoo="jkp") for c in registry.get(aid).meta["columns_required"]}
    )
    for col in all_cols:
        if col in panel:
            continue
        base = rng.uniform(50.0, 500.0, size=(1, len(cols)))
        trend = np.linspace(1.0, 1.8, n_rows)[:, None]
        noise = 1.0 + rng.normal(0.0, 0.05, size=(n_rows, len(cols)))
        vals = np.maximum(base * trend * noise, 1.0)
        if col in ("fund:total_assets", "val:market_cap"):
            vals = vals * 5.0
        elif col in (
            "fund:book_equity",
            "fund:sales",
            "fund:revenue",
            "fund:sales_q",
            "fund:revenue_q",
        ):
            vals = vals * 2.5
        elif col in ("fund:shares_outstanding", "val:shares_outstanding"):
            vals = vals * 100.0
        elif col == "fund:firm_age":
            vals = np.repeat(np.arange(100, 100 + n_rows)[:, None].astype(float), len(cols), axis=1)

        df = pd.DataFrame(vals, index=idx, columns=cols)
        df.iloc[5:10, 3] = 0.0
        df.iloc[15:20, 4] = -np.abs(df.iloc[15:20, 4])
        df.iloc[25, 3] = np.nan
        df.iloc[26, 4] = np.inf
        df.iloc[27, 4] = -np.inf
        panel[col] = df

    panel["close"].iloc[25, 3] = np.nan
    panel["close"].iloc[26, 4] = np.inf
    return panel


@pytest.fixture(scope="module")
def short_edge_panel(registry: Registry) -> dict[str, pd.DataFrame]:
    """Short (25-row) adversarial panel with zero, negative, all-NaN, and +/-inf columns."""
    n_rows = 25
    idx = pd.date_range("2024-01-02", periods=n_rows, freq="B")
    cols = ["CLEAN", "ZERO", "NEG", "ALL_NAN", "INF_MIX"]
    rng = np.random.default_rng(7)
    all_cols = sorted(
        {c for aid in registry.list(zoo="jkp") for c in registry.get(aid).meta["columns_required"]}
    )
    panel: dict[str, pd.DataFrame] = {}
    for col in all_cols:
        arr = np.column_stack(
            [
                rng.uniform(10.0, 200.0, n_rows),
                np.zeros(n_rows),
                -rng.uniform(10.0, 200.0, n_rows),
                np.full(n_rows, np.nan),
                np.where(
                    np.arange(n_rows) % 3 == 0,
                    np.inf,
                    np.where(np.arange(n_rows) % 3 == 1, -np.inf, 50.0),
                ),
            ]
        )
        panel[col] = pd.DataFrame(arr, index=idx, columns=cols)
    return panel


@pytest.fixture(scope="module")
def long_close_panel() -> dict[str, pd.DataFrame]:
    """20+ year daily close panel for verifying multi-year seasonality factors."""
    n_rows = 5200
    rng = np.random.default_rng(123)
    idx = pd.date_range("2000-01-03", periods=n_rows, freq="B")
    cols = ["AAPL", "MSFT", "GOOG"]
    rets = rng.normal(0.0003, 0.012, size=(n_rows, len(cols)))
    close = pd.DataFrame(100.0 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=cols)
    return {"close": close}


def test_registry_discovers_all_jkp_factors(registry: Registry) -> None:
    health = registry.health()
    assert health["loaded"] == 153, f"Expected 153 loaded factors, got {health['loaded']}"
    assert health["failed"] == 0, f"Registry errors: {health['errors']}"
    assert health["errors"] == {}
    assert len(EXPECTED_FACTORS) == 153
    assert registry.list(zoo="jkp") == EXPECTED_FACTORS


def test_alpha_purity_gate() -> None:
    """Every zoo module may only import whitelisted analytical/base modules."""
    py_files = [p for p in ZOO_JKP_DIR.glob("*.py") if not p.name.startswith("_")]
    assert len(py_files) == len(EXPECTED_FACTORS) == 153
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root in ALLOWED_IMPORT_ROOTS, f"{py_file.name} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root in ALLOWED_IMPORT_ROOTS, f"{py_file.name} imports {node.module}"


@pytest.mark.parametrize("alpha_id", EXPECTED_FACTORS)
def test_all_153_factors_compute_contract(
    registry: Registry,
    synthetic_panel: dict[str, pd.DataFrame],
    alpha_id: str,
) -> None:
    out = registry.compute(alpha_id, synthetic_panel)
    ref = synthetic_panel["close"]

    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(ref.index)
    assert out.columns.equals(ref.columns)
    assert out.dtypes.eq(np.float64).all(), f"{alpha_id} dtypes: {out.dtypes.to_dict()}"
    assert not np.isinf(out.to_numpy()).any(), f"{alpha_id} produced +/- inf"

    warmup = registry.get(alpha_id).meta["min_warmup_bars"]
    if warmup < 1350:
        assert (
            np.isfinite(out[["AAPL", "MSFT", "GOOG"]].to_numpy()).any()
        ), f"{alpha_id} returned all-NaN on clean assets despite warmup={warmup} < 1350"


@pytest.mark.parametrize("alpha_id", EXPECTED_FACTORS)
def test_all_153_factors_short_and_adversarial_edge_cases(
    registry: Registry,
    short_edge_panel: dict[str, pd.DataFrame],
    alpha_id: str,
) -> None:
    out = registry.compute(alpha_id, short_edge_panel)
    ref = short_edge_panel["close"]

    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(ref.index)
    assert out.columns.equals(ref.columns)
    assert out.dtypes.eq(np.float64).all(), f"{alpha_id} dtypes: {out.dtypes.to_dict()}"
    assert not np.isinf(out.to_numpy()).any(), f"{alpha_id} produced +/- inf on edge-case panel"


@pytest.mark.parametrize("alpha_id", LONG_SEASONALITY_FACTORS)
def test_long_seasonality_factors_compute_finite_values(
    registry: Registry,
    long_close_panel: dict[str, pd.DataFrame],
    alpha_id: str,
) -> None:
    out = registry.compute(alpha_id, long_close_panel)
    ref = long_close_panel["close"]

    assert isinstance(out, pd.DataFrame)
    assert out.index.equals(ref.index)
    assert out.columns.equals(ref.columns)
    assert out.dtypes.eq(np.float64).all()
    assert not np.isinf(out.to_numpy()).any()
    assert np.isfinite(out.to_numpy()).any(), f"{alpha_id} produced no finite values on 5200-row panel"


@pytest.mark.parametrize(
    ("alpha_id", "col"),
    [
        ("jkp_prc", "close"),
        ("jkp_market_equity", "val:market_cap"),
        ("jkp_age", "fund:firm_age"),
    ],
)
def test_direct_scrape_compute_preserves_values_and_cleans_inf(alpha_id: str, col: str) -> None:
    reg = Registry()
    panel = _sample_panel()
    out = reg.compute(alpha_id, panel)

    expected = panel[col].astype(np.float64).replace([np.inf, -np.inf], np.nan)
    pd.testing.assert_frame_equal(out, expected)
    assert out.dtypes.eq(np.float64).all()
    assert not np.isinf(out.to_numpy()).any()


@pytest.mark.parametrize(
    ("alpha_id", "num_col", "den_col", "expected_aapl"),
    [
        ("jkp_be_me", "fund:book_equity", "val:market_cap", 0.25),
        ("jkp_ni_me", "fund:net_income", "val:market_cap", 0.05),
        ("jkp_gp_at", "fund:gross_profit", "fund:total_assets", 0.40),
        ("jkp_cash_at", "fund:cash", "fund:total_assets", 0.20),
    ],
)
def test_ratio_factors_compute_and_guard_non_positive_denom(
    alpha_id: str,
    num_col: str,
    den_col: str,
    expected_aapl: float,
) -> None:
    reg = Registry()
    panel = _sample_panel()
    out = reg.compute(alpha_id, panel)

    assert np.isclose(out.iloc[0]["AAPL"], expected_aapl)
    # Zero denominator (TSLA) and negative denominator (MSFT row 2) must be NaN
    assert out["TSLA"].isna().all()
    assert np.isnan(out.iloc[2]["MSFT"])
    assert not np.isinf(out.to_numpy()).any()


def test_ret_1_0_warmup_and_return_calculation() -> None:
    reg = Registry()
    panel = _sample_panel(n_rows=25)
    out = reg.compute("jkp_ret_1_0", panel)

    # First 21 rows must be NaN (21-day lag)
    assert out.iloc[:21].isna().all().all()
    # Row 21 AAPL: close[21] / close[0] - 1 = 121 / 100 - 1 = 0.21
    assert np.isclose(out.iloc[21]["AAPL"], 0.21)
    # Row 21 TSLA: close[0] was NaN, so return at row 21 must be NaN
    assert np.isnan(out.iloc[21]["TSLA"])
    # Row 22 MSFT: close[1] was inf (cleaned to NaN), so return at row 22 must be NaN
    assert np.isnan(out.iloc[22]["MSFT"])


def test_missing_column_raises_registry_error() -> None:
    reg = Registry()
    with pytest.raises(RegistryError, match="missing required columns"):
        reg.compute("jkp_prc", {})
