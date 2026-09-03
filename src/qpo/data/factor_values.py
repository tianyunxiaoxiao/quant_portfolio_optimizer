"""Factor value wide-table loading and validation.

The input format is compatible with the legacy qbt system:
- rows are trade dates (DatetimeIndex)
- columns are asset_id strings
- values are numeric factor scores, NaN preserved

The import contract mirrors qbt ``factors/values.py::_coerce_wide_matrix``:
- index is converted to dates and normalized to calendar days (upstream
  exports often carry datetime64[us] timestamps), then sorted ascending;
- column names are ``str().strip()``-ed asset_ids, duplicates rejected;
- values must be numeric-convertible per column — non-numeric columns are
  rejected explicitly instead of being silently coerced to NaN;
- Inf becomes NaN.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FactorValuesStats:
    """Descriptive statistics for a factor value matrix."""

    source_path: str
    n_dates: int
    n_assets: int
    date_start: pd.Timestamp
    date_end: pd.Timestamp
    coverage_ratio: float
    content_hash: str
    direction: int
    direction_locked: bool


def _compute_content_hash(df: pd.DataFrame) -> str:
    """Stable SHA-256 hash over a deterministic byte representation."""
    df_sorted = df.sort_index().sort_index(axis=1)
    # Replace NaN with a sentinel so that hashing is stable; use little-endian float64 bytes.
    arr = df_sorted.to_numpy(dtype=np.float64, na_value=np.nan)
    filled = np.where(np.isnan(arr), np.float64("-1.7976931348623157e+308"), arr)
    h = hashlib.sha256()
    h.update(filled.tobytes(order="C"))
    h.update(str(df_sorted.index[0]).encode("utf-8"))
    h.update(str(df_sorted.index[-1]).encode("utf-8"))
    h.update(str(len(df_sorted.columns)).encode("utf-8"))
    return h.hexdigest()


def inspect_factor_values(
    df: pd.DataFrame,
    *,
    source_path: str | Path = "",
    direction: int | None = None,
) -> dict[str, Any]:
    """Validate a factor value matrix and return a metadata dict.

    Raises:
        ValueError: on any structural or content violation.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"Expected pandas DataFrame, got {type(df).__name__}")

    if df.empty:
        raise ValueError("Factor value matrix is empty.")

    if df.shape[0] < 1 or df.shape[1] < 1:
        raise ValueError(f"Factor value matrix must be 2D non-empty, got shape {df.shape}")

    # Index must be convertible to datetimes without ambiguity.
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            parsed_index = pd.to_datetime(df.index, errors="raise")
        except Exception as exc:  # pragma: no cover
            raise ValueError(f"Factor value index cannot be parsed as dates: {exc}") from exc
        if parsed_index.hasnans:
            raise ValueError("Factor value index contains values that cannot be parsed as dates.")
        df = df.copy()
        df.index = parsed_index

    # Normalize to calendar days (upstream exports commonly carry a
    # datetime64[us] index whose time component is zero but not stripped;
    # keeping it would break downstream get_scores(trade_date) lookups).
    df = df.copy()
    df.index = pd.DatetimeIndex(df.index).normalize()

    # Duplicate dates are checked AFTER normalization so that two rows on the
    # same day with different clock times still collide (they would silently
    # become a duplicate index otherwise).
    if df.index.has_duplicates:
        dup = df.index[df.index.duplicated()].unique()[:3]
        raise ValueError(
            f"Factor value index contains duplicate dates: {[str(d) for d in dup]}"
        )

    # Columns are stripped asset_id strings; the duplicate check runs after
    # stripping so that "A" and "A " still collide.
    columns = [str(c).strip() for c in df.columns]
    if any(not c for c in columns):
        raise ValueError("Factor value columns must be non-empty strings.")
    if len(set(columns)) != len(columns):
        dup_assets = sorted({c for c in columns if columns.count(c) > 1})
        raise ValueError(
            f"Factor value columns contain duplicate asset_ids: {dup_assets[:5]}"
        )
    df.columns = columns

    # Values must be numeric. Numeric dtypes pass as-is; object columns pass
    # only when every value is numeric-convertible (some export tools write
    # numeric payloads as object). Anything else fails loudly instead of
    # silently becoming NaN.
    non_numeric = [
        c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])
    ]
    bad_columns: list[str] = []
    for c in non_numeric:
        try:
            pd.to_numeric(df[c])
        except (TypeError, ValueError):
            bad_columns.append(str(c))
    if bad_columns:
        raise ValueError(
            f"Factor value columns cannot be converted to numeric: {bad_columns[:5]}"
        )

    numeric = df.apply(lambda s: pd.to_numeric(s, errors="raise"))

    # Deterministic ordering (dates ascending, columns ascending), matching
    # the upstream qbt import contract; unsorted exports are accepted.
    numeric = numeric.sort_index().sort_index(axis=1)

    numeric = numeric.replace([np.inf, -np.inf], np.nan)

    if numeric.notna().sum().sum() == 0:
        raise ValueError("Factor value matrix contains no numeric values.")

    # Direction validation.
    if direction is not None and direction not in {-1, 1}:
        raise ValueError(f"direction must be +1 or -1, got {direction}")

    n_dates, n_assets = numeric.shape
    date_start = numeric.index[0]
    date_end = numeric.index[-1]
    coverage_ratio = float(1 - numeric.isna().sum().sum() / numeric.size)

    content_hash = _compute_content_hash(numeric)

    return {
        "source_path": str(source_path),
        "n_dates": n_dates,
        "n_assets": n_assets,
        "date_start": date_start,
        "date_end": date_end,
        "coverage_ratio": coverage_ratio,
        "content_hash": content_hash,
        "direction_locked": direction is not None,
        "direction": direction if direction is not None else 1,
        "normalized_frame": numeric,
    }


def load_factor_values(
    path: str | Path,
    *,
    direction: int = 1,
    data_version: str = "qpo-default",
) -> "FactorValues":
    """Load and normalize a factor value parquet file.

    Args:
        path: Path to the parquet file.
        direction: +1 means higher factor values are better; -1 flips internally.
        data_version: A tag for provenance tracking.

    Returns:
        A FactorValues instance ready for optimization.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Factor values file not found: {path}")

    df = pd.read_parquet(path)
    inspected = inspect_factor_values(df, source_path=path, direction=direction)
    normalized = inspected["normalized_frame"]

    if direction == -1:
        normalized = -normalized

    return FactorValues(
        frame=normalized,
        stats=FactorValuesStats(
            source_path=str(path),
            n_dates=inspected["n_dates"],
            n_assets=inspected["n_assets"],
            date_start=inspected["date_start"],
            date_end=inspected["date_end"],
            coverage_ratio=inspected["coverage_ratio"],
            content_hash=inspected["content_hash"],
            direction=direction,
            direction_locked=True,
        ),
        data_version=data_version,
    )


class FactorValues:
    """Validated, direction-normalized factor value matrix."""

    def __init__(
        self,
        frame: pd.DataFrame,
        stats: FactorValuesStats,
        data_version: str,
    ):
        self.frame = frame
        self.stats = stats
        self.data_version = data_version

    def get_scores(self, date: pd.Timestamp) -> pd.Series:
        """Return factor scores for a given date, dropping NaNs."""
        if date not in self.frame.index:
            raise KeyError(f"Date {date.date()} not in factor value matrix")
        return self.frame.loc[date].dropna()

    def available_dates(self) -> pd.DatetimeIndex:
        return self.frame.index

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"FactorValues(shape={self.frame.shape}, "
            f"dates={self.stats.date_start.date()}~{self.stats.date_end.date()}, "
            f"direction={self.stats.direction}, "
            f"coverage={self.stats.coverage_ratio:.2%})"
        )
