"""Factor value wide-table loading and validation.

The input format is compatible with the legacy qbt system:
- rows are trade dates (DatetimeIndex)
- columns are asset_id strings
- values are numeric factor scores, NaN preserved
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

    if not df.index.is_monotonic_increasing:
        raise ValueError("Factor value dates must be sorted in ascending order.")

    if df.index.has_duplicates:
        raise ValueError("Factor value index contains duplicate dates.")

    # Columns must be non-empty unique strings.
    if not all(isinstance(c, str) and c != "" for c in df.columns):
        raise ValueError("Factor value columns must be non-empty strings.")

    if df.columns.has_duplicates:
        raise ValueError("Factor value columns contain duplicate asset_ids.")

    # Values must be numeric convertible; Inf becomes NaN.
    try:
        numeric = df.apply(lambda s: pd.to_numeric(s, errors="coerce"))
    except Exception as exc:  # pragma: no cover
        raise ValueError(f"Factor values cannot be converted to numeric: {exc}") from exc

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
        "normalized_frame": numeric.sort_index().sort_index(axis=1),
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
