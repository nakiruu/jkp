"""Alpha registry: AST-scan zoo modules, validate metadata, lazy-import on compute.

Matches the HKUDS/Vibe-Trading ``agent/src/factors/registry.py`` contract so
every module under ``src/factors/zoo/jkp/`` is drop-in compatible.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from src.factors.base import Alpha

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
_MAX_PY_BYTES = 200_000

Theme = Literal[
    "momentum",
    "reversal",
    "volume",
    "volatility",
    "quality",
    "value",
    "liquidity",
    "microstructure",
    "sentiment",
    "growth",
    "leverage",
]

_PRICE_COLS = {"open", "high", "low", "close", "volume", "vwap", "amount"}

PanelColumn = str

Universe = Literal[
    "equity_us",
    "equity_cn",
    "equity_hk",
    "equity_in",
    "equity_kr",
    "crypto",
    "futures",
]

MAX_DECAY_HORIZON = 512


def validate_columns_required(cols: list[str]) -> None:
    """Validate declared panel columns against price, ``fund:``, ``val:``, and ``mkt:`` namespaces."""
    for column in cols:
        if column in _PRICE_COLS:
            continue
        if column.startswith("fund:"):
            continue
        if column.startswith("val:"):
            continue
        if column.startswith("mkt:"):
            continue
        raise ValueError(f"unknown panel column: {column}")


class AlphaMeta(BaseModel):
    """Strict metadata schema matching ``__alpha_meta__`` in each factor module."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9]+_[a-z0-9_]+$")
    nickname: str | None = None
    theme: list[Theme]
    formula_latex: str
    columns_required: list[PanelColumn]
    extras_required: list[str] = Field(default_factory=list)
    requires_sector: bool = False
    universe: list[Universe]
    frequency: list[str]
    decay_horizon: int = Field(ge=0, le=MAX_DECAY_HORIZON)
    min_warmup_bars: int = Field(ge=0)
    notes: str = ""

    @field_validator("columns_required")
    @classmethod
    def _check_columns_required(cls, v: list[str]) -> list[str]:
        validate_columns_required(v)
        return v


class RegistryError(RuntimeError):
    """Raised when a factor cannot be resolved, validated, or computed."""


def load_alpha_meta_from_py(path: Path) -> AlphaMeta:
    """Extract and validate ``__alpha_meta__`` via AST without importing the module."""
    raw = path.read_bytes()
    if len(raw) > _MAX_PY_BYTES:
        raise RegistryError(f"{path} exceeds max size ({_MAX_PY_BYTES} bytes)")
    tree = ast.parse(raw.decode("utf-8"), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "__alpha_meta__":
                    data = ast.literal_eval(node.value)
                    if not isinstance(data, dict):
                        raise RegistryError(f"__alpha_meta__ in {path} is not a dict")
                    return AlphaMeta.model_validate(data)
    raise RegistryError(f"__alpha_meta__ not found in {path}")


class Registry:
    """Discovers and executes factor modules under ``src/factors/zoo/<zoo>/<name>.py``."""

    def __init__(self, zoo_root: Path | None = None) -> None:
        self._zoo_root = zoo_root or (Path(__file__).resolve().parent / "zoo")
        self._alphas: dict[str, Alpha] = {}
        self._errors: dict[str, str] = {}
        self._scan()

    def _scan(self) -> None:
        if not self._zoo_root.is_dir():
            return
        for zoo_dir in sorted(self._zoo_root.iterdir()):
            if not zoo_dir.is_dir() or zoo_dir.name.startswith("_"):
                continue
            zoo_id = zoo_dir.name
            if not _ID_RE.match(zoo_id):
                continue
            for py_file in sorted(zoo_dir.glob("*.py")):
                if py_file.name.startswith("_"):
                    continue
                short_id = py_file.stem
                if not _ID_RE.match(short_id):
                    self._errors[str(py_file)] = f"invalid filename id: {short_id}"
                    continue
                try:
                    meta = load_alpha_meta_from_py(py_file)
                except (RegistryError, ValidationError, SyntaxError, ValueError) as exc:
                    self._errors[str(py_file)] = str(exc)
                    continue
                expected_id = f"{zoo_id}_{short_id}"
                if meta.id != expected_id:
                    self._errors[str(py_file)] = (
                        f"meta id {meta.id!r} does not match expected {expected_id!r}"
                    )
                    continue
                module_path = f"src.factors.zoo.{zoo_id}.{short_id}"
                self._alphas[meta.id] = Alpha(
                    id=meta.id,
                    zoo=zoo_id,
                    module_path=module_path,
                    meta=meta.model_dump(),
                )

    def list(
        self,
        zoo: str | None = None,
        theme: str | None = None,
        universe: str | None = None,
    ) -> list[str]:
        """Return sorted registered factor IDs matching optional filters."""
        out: list[str] = []
        for alpha_id, alpha in sorted(self._alphas.items()):
            if zoo is not None and alpha.zoo != zoo:
                continue
            if theme is not None and theme not in alpha.meta["theme"]:
                continue
            if universe is not None and universe not in alpha.meta["universe"]:
                continue
            out.append(alpha_id)
        return out

    def get(self, alpha_id: str) -> Alpha:
        """Return the ``Alpha`` handle for ``alpha_id``."""
        if alpha_id not in self._alphas:
            raise RegistryError(f"unknown alpha: {alpha_id}")
        return self._alphas[alpha_id]

    def compute(self, alpha_id: str, panel: dict[str, pd.DataFrame]) -> pd.DataFrame:
        """Import the factor module and evaluate ``compute(panel)``."""
        alpha = self.get(alpha_id)
        missing = [c for c in alpha.meta["columns_required"] if c not in panel]
        if missing:
            raise RegistryError(f"{alpha_id} missing required columns: {missing}")
        mod = importlib.import_module(alpha.module_path)
        result = mod.compute(panel)
        if not isinstance(result, pd.DataFrame):
            raise RegistryError(f"{alpha_id}.compute must return pd.DataFrame")
        arr = result.to_numpy(dtype=np.float64, copy=False)
        if np.isinf(arr).any():
            raise RegistryError(f"{alpha_id}.compute returned +/- inf")
        return result

    def health(self) -> dict[str, Any]:
        """Return registry discovery summary."""
        return {
            "loaded": len(self._alphas),
            "failed": len(self._errors),
            "errors": dict(self._errors),
        }
