"""Alpha Zoo base types and operators.

Operators act on wide ``pd.DataFrame`` panels where ``index = trading_date``
(DatetimeIndex) and ``columns = instrument_code`` (str). Every factor
``compute(panel)`` returns a float64 DataFrame of the same shape with NaN
preserved for missing data and +/- inf replaced by NaN.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class Alpha:
    """Lightweight handle for a registered factor."""

    id: str
    zoo: str
    module_path: str
    meta: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AlphaCompute(Protocol):
    """Structural protocol every factor ``.py`` module satisfies."""

    def __call__(self, panel: dict[str, pd.DataFrame]) -> pd.DataFrame: ...


def as_clean_float(df: pd.DataFrame) -> pd.DataFrame:
    """Return a float64 DataFrame with +/- inf replaced by NaN."""
    out = df if df.dtypes.eq(np.float64).all() else df.astype(np.float64)
    return out.replace([np.inf, -np.inf], np.nan)


def safe_div(
    num: pd.DataFrame,
    den: pd.DataFrame,
    *,
    positive_denom: bool = False,
) -> pd.DataFrame:
    """Element-wise division returning NaN where denominator is zero/non-finite.

    When ``positive_denom=True``, non-positive denominators (<= 0) also yield NaN,
    matching JKP's positive-scaling-denominator convention (e.g. ME > 0, AT > 0).
    """
    num_f = as_clean_float(num)
    den_f = as_clean_float(den)
    valid_den = den_f.where(den_f > 0) if positive_denom else den_f.where(den_f != 0)
    return as_clean_float(num_f.div(valid_den))


def delay(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Lag observations by ``n >= 1`` rows (enforces lookahead ban)."""
    if n < 1:
        raise ValueError("delay requires n >= 1 (lookahead ban)")
    return as_clean_float(df).shift(n)


def _resolve_window(window: int, min_periods: int | None, *, min_window: int = 1) -> int:
    """Validate rolling ``window`` and resolve ``min_periods`` (defaulting to ``window``)."""
    if window < min_window:
        raise ValueError(f"window must be >= {min_window}, got {window}")
    mp = window if min_periods is None else min_periods
    if mp < 1 or mp > window:
        raise ValueError(f"min_periods must be in [1, {window}], got {mp}")
    return mp


def delta(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """Lag difference ``x_t - x_{t-n}`` for ``n >= 1``."""
    clean = as_clean_float(df)
    return as_clean_float(clean.sub(delay(clean, n)))


def pct_change(
    df: pd.DataFrame,
    n: int,
    *,
    positive_denom: bool = True,
) -> pd.DataFrame:
    """Percentage change ``(x_t - x_{t-n}) / x_{t-n}`` for ``n >= 1``."""
    clean = as_clean_float(df)
    lagged = delay(clean, n)
    return safe_div(clean.sub(lagged), lagged, positive_denom=positive_denom)


def scaled_change(
    df: pd.DataFrame,
    scale: pd.DataFrame,
    n: int,
    *,
    positive_denom: bool = True,
) -> pd.DataFrame:
    """Scaled change ``(x_t - x_{t-n}) / scale_t`` for ``n >= 1``."""
    return safe_div(delta(df, n), scale, positive_denom=positive_denom)


def simple_ret(close: pd.DataFrame, periods: int = 1) -> pd.DataFrame:
    """Simple price return over ``periods >= 1`` bars with positive-price guard."""
    return pct_change(close, periods, positive_denom=True)


def rank(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional percentile rank across columns (``axis=1``, NaNs preserved)."""
    return as_clean_float(as_clean_float(df).rank(axis=1, pct=True, na_option="keep"))


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional z-score across columns (``axis=1``, ``ddof=1``, zero-std -> NaN)."""
    clean = as_clean_float(df)
    mean = clean.mean(axis=1)
    std = clean.std(axis=1, ddof=1)
    std = std.where(std > 0)
    return as_clean_float(clean.sub(mean, axis=0).div(std, axis=0))


def ts_mean(
    df: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling mean over ``window`` bars."""
    mp = _resolve_window(window, min_periods)
    return as_clean_float(as_clean_float(df).rolling(window, min_periods=mp).mean())


def ts_sum(
    df: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling sum over ``window`` bars."""
    mp = _resolve_window(window, min_periods)
    return as_clean_float(as_clean_float(df).rolling(window, min_periods=mp).sum())


def ts_std(
    df: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling sample standard deviation (``ddof=1``) over ``window`` bars."""
    mp = _resolve_window(window, min_periods)
    return as_clean_float(as_clean_float(df).rolling(window, min_periods=mp).std(ddof=1))


def ts_max(
    df: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling maximum over ``window`` bars."""
    mp = _resolve_window(window, min_periods)
    return as_clean_float(as_clean_float(df).rolling(window, min_periods=mp).max())


def ts_min(
    df: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling minimum over ``window`` bars."""
    mp = _resolve_window(window, min_periods)
    return as_clean_float(as_clean_float(df).rolling(window, min_periods=mp).min())


def ts_skew(
    df: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling sample skewness over ``window`` bars."""
    mp = _resolve_window(window, min_periods)
    clean = as_clean_float(df)
    out = clean.rolling(window, min_periods=mp).skew()
    # Guard zero-variance windows where floating-point cancellation can yield non-NaN noise.
    std = clean.rolling(window, min_periods=mp).std(ddof=1)
    return as_clean_float(out.where(std > 1e-15))


def _align_pair(x: pd.DataFrame, y: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean, align, and apply pairwise-complete NaN masking to two panels."""
    x_c, y_c = as_clean_float(x).align(as_clean_float(y), join="outer")
    valid = x_c.notna() & y_c.notna()
    return x_c.where(valid), y_c.where(valid)


def ts_cov(
    x: pd.DataFrame,
    y: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling sample covariance (``ddof=1``) on pairwise-complete observations."""
    mp = _resolve_window(window, min_periods)
    x_v, y_v = _align_pair(x, y)
    return as_clean_float(x_v.rolling(window, min_periods=mp).cov(y_v))


def ts_corr(
    x: pd.DataFrame,
    y: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling Pearson correlation on pairwise-complete observations."""
    mp = _resolve_window(window, min_periods)
    x_v, y_v = _align_pair(x, y)
    return as_clean_float(x_v.rolling(window, min_periods=mp).corr(y_v))


def ts_beta(
    y: pd.DataFrame,
    x: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling OLS slope ``Cov(y, x) / Var(x)`` on pairwise-complete observations."""
    mp = _resolve_window(window, min_periods)
    y_v, x_v = _align_pair(y, x)
    cov = y_v.rolling(window, min_periods=mp).cov(x_v)
    var = x_v.rolling(window, min_periods=mp).var(ddof=1)
    return safe_div(cov, var, positive_denom=True)


def ts_topk_mean(
    df: pd.DataFrame,
    window: int,
    k: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling mean of the ``k`` largest finite values in each ``window``."""
    mp = _resolve_window(window, min_periods)
    if k < 1 or k > window:
        raise ValueError(f"k must be in [1, {window}], got {k}")
    clean = as_clean_float(df)
    n_rows, n_cols = clean.shape
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows == 0 or n_cols == 0:
        return pd.DataFrame(out, index=clean.index, columns=clean.columns, dtype=np.float64)

    arr = clean.to_numpy(dtype=np.float64, copy=False)
    min_req = max(mp, k)

    # Warmup rows 0 .. min(window - 1, n_rows) - 1 when min_req < window.
    warmup_end = min(window - 1, n_rows)
    if min_req <= warmup_end:
        for t in range(min_req - 1, warmup_end):
            sub = arr[: t + 1, :]
            valid_counts = np.isfinite(sub).sum(axis=0)
            filled = np.where(np.isfinite(sub), sub, -np.inf)
            topk = np.partition(filled, -k, axis=0)[-k:, :]
            means = topk.mean(axis=0)
            out[t, :] = np.where(valid_counts >= min_req, means, np.nan)

    # Full rolling windows for t >= window - 1.
    if n_rows >= window:
        # Shape: (n_rows - window + 1, n_cols, window)
        win = np.lib.stride_tricks.sliding_window_view(arr, window, axis=0)
        finite = np.isfinite(win)
        valid_counts = finite.sum(axis=-1)
        filled = np.where(finite, win, -np.inf)
        topk = np.partition(filled, -k, axis=-1)[..., -k:]
        means = topk.mean(axis=-1)
        out[window - 1 :, :] = np.where(valid_counts >= min_req, means, np.nan)

    return as_clean_float(pd.DataFrame(out, index=clean.index, columns=clean.columns))


def _prepare_ols_arrays(
    y: pd.DataFrame,
    factors: list[pd.DataFrame],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Clean and align ``y`` and ``factors`` into float64 numpy arrays."""
    y_c = as_clean_float(y)
    y_arr = y_c.to_numpy(dtype=np.float64, copy=False)
    n_rows, n_cols = y_arr.shape
    p = len(factors)
    if p == 0:
        f_arr = np.empty((n_rows, n_cols, 0), dtype=np.float64)
    else:
        f_arr = np.empty((n_rows, n_cols, p), dtype=np.float64)
        for j, f in enumerate(factors):
            f_aligned = as_clean_float(f).reindex(index=y_c.index, columns=y_c.columns)
            f_arr[:, :, j] = f_aligned.to_numpy(dtype=np.float64, copy=False)
    return y_c, y_arr, f_arr


def _sample_skew_1d(arr: np.ndarray) -> float:
    """Adjusted Fisher-Pearson sample skewness matching ``pd.Series.skew()``."""
    n = arr.size
    if n < 3:
        return np.nan
    centered = arr - float(np.mean(arr))
    m2 = float(np.dot(centered, centered)) / (n - 1)
    if not np.isfinite(m2) or m2 <= 1e-30:
        return np.nan
    std = np.sqrt(m2)
    m3 = float(np.sum((centered / std) ** 3))
    val = (n / ((n - 1) * (n - 2))) * m3
    return val if np.isfinite(val) else np.nan


def ts_resid_std(
    y: pd.DataFrame,
    factors: list[pd.DataFrame],
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling OLS residual standard deviation (``ddof=1``) with intercept."""
    mp = _resolve_window(window, min_periods)
    y_c, y_arr, f_arr = _prepare_ols_arrays(y, factors)
    n_rows, n_cols = y_arr.shape
    p = f_arr.shape[2]
    min_obs = max(mp, p + 2)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < min_obs or n_cols == 0:
        return pd.DataFrame(out, index=y_c.index, columns=y_c.columns, dtype=np.float64)

    for c in range(n_cols):
        yc = y_arr[:, c]
        fc = f_arr[:, c, :]
        valid_all = np.isfinite(yc) & (np.all(np.isfinite(fc), axis=1) if p > 0 else True)
        for t in range(min_obs - 1, n_rows):
            start = max(0, t - window + 1)
            v = valid_all[start : t + 1]
            n = int(v.sum())
            if n < min_obs:
                continue
            yw = yc[start : t + 1][v]
            if p == 0:
                out[t, c] = float(np.std(yw, ddof=1))
            else:
                xw = np.empty((n, p + 1), dtype=np.float64)
                xw[:, 0] = 1.0
                xw[:, 1:] = fc[start : t + 1][v]
                coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
                resid = yw - xw @ coef
                out[t, c] = float(np.std(resid, ddof=1))

    return as_clean_float(pd.DataFrame(out, index=y_c.index, columns=y_c.columns))


def ts_resid_skew(
    y: pd.DataFrame,
    factors: list[pd.DataFrame],
    window: int,
    min_periods: int | None = None,
) -> pd.DataFrame:
    """Trailing rolling OLS residual sample skewness with intercept."""
    mp = _resolve_window(window, min_periods)
    y_c, y_arr, f_arr = _prepare_ols_arrays(y, factors)
    n_rows, n_cols = y_arr.shape
    p = f_arr.shape[2]
    min_obs = max(mp, p + 2, 3)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < min_obs or n_cols == 0:
        return pd.DataFrame(out, index=y_c.index, columns=y_c.columns, dtype=np.float64)

    for c in range(n_cols):
        yc = y_arr[:, c]
        fc = f_arr[:, c, :]
        valid_all = np.isfinite(yc) & (np.all(np.isfinite(fc), axis=1) if p > 0 else True)
        for t in range(min_obs - 1, n_rows):
            start = max(0, t - window + 1)
            v = valid_all[start : t + 1]
            n = int(v.sum())
            if n < min_obs:
                continue
            yw = yc[start : t + 1][v]
            if p == 0:
                out[t, c] = _sample_skew_1d(yw)
            else:
                xw = np.empty((n, p + 1), dtype=np.float64)
                xw[:, 0] = 1.0
                xw[:, 1:] = fc[start : t + 1][v]
                coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
                resid = yw - xw @ coef
                out[t, c] = _sample_skew_1d(resid)

    return as_clean_float(pd.DataFrame(out, index=y_c.index, columns=y_c.columns))


def ts_resid_cumret(
    y: pd.DataFrame,
    factors: list[pd.DataFrame],
    window: int,
    skip: int = 0,
    min_periods: int | None = None,
    *,
    standardize: bool = False,
) -> pd.DataFrame:
    """Trailing cumulative (or standardized) factor-adjusted residual return.

    Fits rolling OLS ``y = alpha + beta' f + eps`` over the trailing ``window``
    rows ending at ``t`` (lookahead-free). Over the window excluding the most
    recent ``skip`` rows:
    - When ``standardize=False`` (default): compounds ``y - beta' f``.
    - When ``standardize=True``: returns ``sum(eps) / std(eps, ddof=1)``
      (Blitz, Huij & Martens 2011 residual momentum).
    """
    mp = _resolve_window(window, min_periods)
    if skip < 0 or skip >= window:
        raise ValueError(f"skip must be in [0, {window - 1}], got {skip}")
    y_c, y_arr, f_arr = _prepare_ols_arrays(y, factors)
    n_rows, n_cols = y_arr.shape
    p = f_arr.shape[2]
    min_obs = max(mp, p + 2)
    out = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    if n_rows < min_obs or n_cols == 0:
        return pd.DataFrame(out, index=y_c.index, columns=y_c.columns, dtype=np.float64)

    for c in range(n_cols):
        yc = y_arr[:, c]
        fc = f_arr[:, c, :]
        valid_all = np.isfinite(yc) & (np.all(np.isfinite(fc), axis=1) if p > 0 else True)
        for t in range(min_obs - 1, n_rows):
            start = max(0, t - window + 1)
            end = t + 1
            length = end - start
            if length <= skip:
                continue
            v = valid_all[start:end]
            n = int(v.sum())
            if n < min_obs:
                continue
            ns_len = length - skip
            v_ns = v[:ns_len]
            if not v_ns.any():
                continue
            yw_all = yc[start:end]
            yw = yw_all[v]
            if p == 0:
                r_resid = yw_all[:ns_len][v_ns]
                eps = r_resid - float(np.mean(yw))
            else:
                fw_all = fc[start:end]
                xw = np.empty((n, p + 1), dtype=np.float64)
                xw[:, 0] = 1.0
                xw[:, 1:] = fw_all[v]
                coef, *_ = np.linalg.lstsq(xw, yw, rcond=None)
                r_resid = yw_all[:ns_len][v_ns] - fw_all[:ns_len][v_ns] @ coef[1:]
                eps = r_resid - coef[0]
            if standardize:
                if eps.size < 2:
                    continue
                sd = float(np.std(eps, ddof=1))
                if sd <= 0.0 or not np.isfinite(sd):
                    continue
                out[t, c] = float(np.sum(eps)) / sd
            else:
                out[t, c] = float(np.prod(1.0 + r_resid) - 1.0)

    return as_clean_float(pd.DataFrame(out, index=y_c.index, columns=y_c.columns))


def ts_ar1(
    y: pd.DataFrame,
    window: int,
    min_periods: int | None = None,
    *,
    lag: int = 1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Trailing rolling AR(1) ``y_t = phi0 + phi1 * y_{t-lag} + eps_t``.

    Returns ``(phi1, resid_std)`` as float64 DataFrames with NaN wherever
    fewer than ``max(min_periods, 3)`` valid ``(y_t, y_{t-lag})`` pairs exist
    or ``Var(y_{t-lag}) == 0``.
    """
    mp = _resolve_window(window, min_periods)
    if lag < 1:
        raise ValueError(f"lag must be >= 1, got {lag}")
    y_c = as_clean_float(y)
    y_lag = delay(y_c, lag)
    y_v, x_v = _align_pair(y_c, y_lag)

    min_obs = max(mp, 3)
    if min_obs > window:
        empty = pd.DataFrame(np.nan, index=y_c.index, columns=y_c.columns, dtype=np.float64)
        return empty, empty.copy()

    cov = y_v.rolling(window, min_periods=min_obs).cov(x_v)
    var_x = x_v.rolling(window, min_periods=min_obs).var(ddof=1)
    var_y = y_v.rolling(window, min_periods=min_obs).var(ddof=1)

    phi1 = safe_div(cov, var_x, positive_denom=True)
    # SSE / (n - 1) = Var(y) - phi1 * Cov(y, x); clamp tiny negative float noise to 0.
    resid_var = (var_y - phi1 * cov).clip(lower=0.0)
    resid_std = as_clean_float(np.sqrt(resid_var).where(phi1.notna()))
    return phi1, resid_std
