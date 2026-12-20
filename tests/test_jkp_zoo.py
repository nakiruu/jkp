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


def _sample_panel() -> dict[str, pd.DataFrame]:
    idx = pd.date_range("2024-01-02", periods=3, freq="B")
    cols = ["AAPL", "MSFT", "TSLA"]
    return {
        "close": pd.DataFrame(
            [[185.0, 370.0, np.nan], [186.5, np.inf, 248.0], [184.0, 372.0, 245.5]],
            index=idx,
            columns=cols,
        ),
        "val:market_cap": pd.DataFrame(
            [[2.9e12, 2.75e12, 7.9e11], [2.92e12, 2.76e12, np.nan], [2.88e12, 2.77e12, 7.8e11]],
            index=idx,
            columns=cols,
        ),
        "fund:firm_age": pd.DataFrame(
            [[516.0, 454.0, 162.0], [517.0, 455.0, 163.0], [518.0, np.nan, 164.0]],
            index=idx,
            columns=cols,
        ),
    }


def test_registry_discovers_all_jkp_factors() -> None:
    reg = Registry()
    health = reg.health()
    assert health["failed"] == 0, f"Registry errors: {health['errors']}"
    assert reg.list(zoo="jkp") == ["jkp_age", "jkp_market_equity", "jkp_prc"]


def test_alpha_purity_gate() -> None:
    """Every zoo module may only import whitelisted analytical/base modules."""
    py_files = [p for p in ZOO_JKP_DIR.glob("*.py") if not p.name.startswith("_")]
    assert len(py_files) == 3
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


def test_missing_column_raises_registry_error() -> None:
    reg = Registry()
    with pytest.raises(RegistryError, match="missing required columns"):
        reg.compute("jkp_prc", {})
