"""Benchmark / index weight loading."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class BenchmarkLoader:
    """Load benchmark weights from index membership or custom weight files."""

    def __init__(self, weights_df: pd.DataFrame | None = None):
        """weights_df is a long table with columns ['date', 'asset_id', 'weight']."""
        if weights_df is not None:
            self.weights_df = self._normalize(weights_df)
            self._index = self.weights_df.set_index(["date", "asset_id"]).sort_index()
        else:
            self.weights_df = None
            self._index = None

    @classmethod
    def from_index_membership(
        cls,
        path: str | Path,
        index_code: str,
    ) -> "BenchmarkLoader":
        """Load from legacy index_membership parquet.

        Legacy format columns: snapshot_date, asset_id, weight, source_file.
        """
        path = Path(path)
        candidate = path / f"{index_code}_monthly.parquet"
        if not candidate.exists():
            candidate = path / f"{index_code}.parquet"
        if not candidate.exists():
            raise FileNotFoundError(f"Benchmark membership file not found for {index_code} in {path}")

        df = pd.read_parquet(candidate)
        if "snapshot_date" in df.columns:
            df = df.rename(columns={"snapshot_date": "date"})
        if "weight" not in df.columns:
            # Equal-weight fallback when membership file has no weights.
            df["weight"] = 1.0
        df["date"] = pd.to_datetime(df["date"])
        return cls(df[["date", "asset_id", "weight"]])

    @classmethod
    def from_weights_file(cls, path: str | Path) -> "BenchmarkLoader":
        df = pd.read_parquet(path)
        return cls(df)

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        if "weight" not in df.columns:
            raise ValueError("Benchmark weights DataFrame must contain 'weight' column")
        # Normalize weights to sum to 1 per date.
        sums = df.groupby("date")["weight"].transform("sum")
        df["weight"] = df["weight"] / sums
        return df

    def get_weights(
        self,
        date: pd.Timestamp,
        asset_ids: list[str] | None = None,
    ) -> pd.Series:
        """Return benchmark weights for a date, reindexed to asset_ids.

        Missing assets get weight 0. Weights are re-normalized to sum to 1.
        """
        if self._index is None:
            return pd.Series(dtype=float)

        date = date.normalize()
        try:
            # Point-in-time: take the single latest snapshot dated <= date.
            # (A per-asset asof would keep members that the index has since
            # removed, inflating the benchmark to the historical union.)
            snap_dates = self._index.index.get_level_values("date")
            eligible = snap_dates[snap_dates <= date]
            if len(eligible) == 0:
                return pd.Series(dtype=float) if asset_ids is None else pd.Series(0.0, index=asset_ids)
            snap = eligible.max()
            weights = self._index.xs(snap, level="date")["weight"]
        except KeyError:
            weights = pd.Series(dtype=float)

        if asset_ids is not None:
            weights = weights.reindex(asset_ids, fill_value=0.0)

        total = weights.sum()
        if total > 0:
            weights = weights / total
        return weights

    def __repr__(self) -> str:  # pragma: no cover
        if self.weights_df is None:
            return "BenchmarkLoader(empty)"
        return f"BenchmarkLoader(dates={self.weights_df['date'].min().date()}~{self.weights_df['date'].max().date()}, assets={self.weights_df['asset_id'].nunique()})"
