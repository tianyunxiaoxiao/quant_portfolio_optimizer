"""Price data loading and panel construction.

Performance design (2026-09-07 refactor):

- The on-disk long tables carry ~28 columns (OHLC, valuation, strings, ...).
  ``from_parquet`` now reads **only** the columns this system can use
  (``asset_id``, ``date`` and the adjusted price fields), which removes the
  dominant memory cost of the old implementation (~8 GB RSS for 12 years of
  data).
- The long table is pivoted **once** into wide ``date x asset`` panels
  (float32 storage, one panel per price field).  All lookups
  (``get_price`` / ``get_prices`` / ``get_returns``) are O(1) panel slices
  instead of repeated masks/pivots over millions of rows.
- Returned series/frames are promoted to float64 so downstream CVXPY and
  risk-model arithmetic runs in double precision (the parquet source is
  float32; promotion is exact).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from qpo.data.calendar import TradingCalendar

PriceField = Literal["adj_close", "adj_vwap", "adj_open", "adj_high", "adj_low"]

#: Fields that are pivoted into resident panels when present in the source.
PANEL_FIELDS: tuple[str, ...] = ("adj_vwap", "adj_close", "adj_open", "adj_high", "adj_low")


class PriceLoader:
    """Load daily price parquet files and expose point-in-time wide panels."""

    REQUIRED_COLUMNS = {"asset_id", "date", "adj_close", "adj_vwap"}

    def __init__(self, price_df: pd.DataFrame, calendar: TradingCalendar | None = None):
        df = self._normalize(price_df)
        self.calendar = calendar
        self._n_rows = int(len(df))
        self._panels = self._build_panels([df])
        self._dates = self._panels["adj_vwap"].index
        self._assets = self._panels["adj_vwap"].columns

    @classmethod
    def from_parquet(cls, path: str | Path, calendar: TradingCalendar | None = None) -> "PriceLoader":
        path = Path(path)
        if path.is_dir():
            files = sorted(path.glob("daily_prices_*.parquet"))
            if not files:
                raise ValueError(f"No daily_prices_*.parquet files found in {path}")
        else:
            files = [path]
        # Pivot each file separately and concatenate the small wide panels:
        # avoids ever holding the full multi-year long table plus its pivot
        # at the same time (peak RSS ~0.4 GB instead of ~2.7 GB).
        instance = object.__new__(cls)
        instance.calendar = calendar
        instance._n_rows = 0
        instance._panels = {}
        for file in files:
            df = instance._normalize(cls._read_price_file(file))
            instance._n_rows += int(len(df))
            panels = instance._build_panels([df])
            del df  # release the year's long table before reading the next
            if not instance._panels:
                instance._panels = panels
            else:
                for field, panel in panels.items():
                    if field in instance._panels:
                        instance._panels[field] = pd.concat(
                            [instance._panels[field], panel]
                        ).sort_index()
                    else:
                        instance._panels[field] = panel
        instance._dates = instance._panels["adj_vwap"].index
        instance._assets = instance._panels["adj_vwap"].columns
        return instance

    def _build_panels(self, dfs: list[pd.DataFrame]) -> dict[str, pd.DataFrame]:
        df = dfs[0]
        available = [f for f in PANEL_FIELDS if f in df.columns]
        # A single multi-field pivot is nearly as cheap as a single-field one.
        pivoted = df.pivot(index="date", columns="asset_id", values=available)
        pivoted = pivoted.sort_index()
        panels: dict[str, pd.DataFrame] = {}
        for field in available:
            panel = pivoted[field] if len(available) > 1 else pivoted
            panel.columns = pd.Index([str(c) for c in panel.columns], name="asset_id")
            panels[field] = panel.astype("float32")
        if "adj_vwap" not in panels or "adj_close" not in panels:
            raise ValueError(
                f"Price data missing required columns: "
                f"{self.REQUIRED_COLUMNS - set(df.columns)}"
            )
        return panels

    @staticmethod
    def _read_price_file(path: Path) -> pd.DataFrame:
        """Read a price parquet keeping only the columns qpo can use."""
        import pyarrow.parquet as pq

        schema_names = set(pq.ParquetFile(path).schema_arrow.names)
        wanted = ["asset_id", "date"] + [f for f in PANEL_FIELDS if f in schema_names]
        missing = {"asset_id", "date", "adj_close", "adj_vwap"} - set(wanted)
        if missing:
            raise ValueError(f"Price data missing required columns: {missing}")
        return pd.read_parquet(path, columns=wanted)

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Price data missing required columns: {missing}")
        df = df[["asset_id", "date"] + [f for f in PANEL_FIELDS if f in df.columns]]
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.normalize()
        df["asset_id"] = df["asset_id"].astype(str)
        return df

    # ------------------------------------------------------------------ panels

    def panel(self, field: str = "adj_vwap") -> pd.DataFrame:
        """Return the resident wide ``date x asset`` panel for ``field`` (float32)."""
        try:
            return self._panels[field]
        except KeyError:
            raise ValueError(
                f"Price field '{field}' is not loaded; available: {sorted(self._panels)}"
            ) from None

    @property
    def assets(self) -> pd.Index:
        return self._assets

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self._dates

    # ----------------------------------------------------------------- lookups

    def get_price(
        self,
        asset_id: str,
        date: pd.Timestamp,
        field: PriceField = "adj_vwap",
    ) -> float | None:
        """Return a single price or None if unavailable."""
        panel = self._panels.get(field)
        if panel is None:
            return None
        date = date.normalize()
        if date not in panel.index or asset_id not in panel.columns:
            return None
        value = panel.at[date, asset_id]
        if pd.isna(value):
            return None
        return float(value)

    def get_prices(
        self,
        asset_ids: list[str],
        date: pd.Timestamp,
        field: PriceField = "adj_vwap",
    ) -> pd.Series:
        """Return float64 prices for multiple assets on a single date."""
        panel = self._panels[field]
        date = pd.Timestamp(date).normalize()
        if date in panel.index:
            row = panel.loc[date]
        else:
            row = pd.Series(np.nan, index=panel.columns, dtype="float32")
        prices = row.reindex(asset_ids).astype("float64")
        prices.index.name = "asset_id"
        prices.name = field
        return prices

    def get_returns(
        self,
        asset_ids: list[str],
        start: pd.Timestamp,
        end: pd.Timestamp,
        field: Literal["adj_close", "adj_vwap"] = "adj_vwap",
    ) -> pd.DataFrame:
        """Return a float64 T x n DataFrame of daily returns over [start, end]."""
        panel = self._panels[field]
        start = pd.Timestamp(start).normalize()
        end = pd.Timestamp(end).normalize()
        window = panel.loc[start:end].reindex(columns=asset_ids)
        # Promote to float64 BEFORE differencing so returns are computed in
        # double precision (float32 pct_change loses ~1e-7 relative).
        returns = window.astype("float64").pct_change()
        return returns.dropna(how="all")

    def get_trade_date_prices(
        self,
        asset_ids: list[str],
        trade_date: pd.Timestamp,
        field: Literal["adj_close", "adj_vwap"] = "adj_vwap",
    ) -> pd.Series:
        """Return execution prices for a trade date (T+1 convention entry point)."""
        return self.get_prices(asset_ids, trade_date, field=field)

    def available_dates(self) -> pd.DatetimeIndex:
        return self._dates

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"PriceLoader(rows={self._n_rows}, assets={len(self._assets)}, "
            f"dates={self._dates[0].date()}~{self._dates[-1].date()}, "
            f"fields={sorted(self._panels)})"
        )
