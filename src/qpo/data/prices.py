"""Price data loading and panel construction."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd

from qpo.data.calendar import TradingCalendar


class PriceLoader:
    """Load daily price long-table parquet files and expose point-in-time panels."""

    REQUIRED_COLUMNS = {"asset_id", "date", "adj_close", "adj_vwap"}

    def __init__(self, price_df: pd.DataFrame, calendar: TradingCalendar | None = None):
        self.price_df = self._normalize(price_df)
        self.calendar = calendar
        self._price_index = self.price_df.set_index(["asset_id", "date"]).sort_index()

    @classmethod
    def from_parquet(cls, path: str | Path, calendar: TradingCalendar | None = None) -> "PriceLoader":
        path = Path(path)
        if path.is_dir():
            files = sorted(path.glob("daily_prices_*.parquet"))
            if not files:
                raise ValueError(f"No daily_prices_*.parquet files found in {path}")
            dfs = [pd.read_parquet(f) for f in files]
            df = pd.concat(dfs, ignore_index=True)
        else:
            df = pd.read_parquet(path)
        return cls(df, calendar=calendar)

    def _normalize(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"])
        missing = self.REQUIRED_COLUMNS - set(df.columns)
        if missing:
            raise ValueError(f"Price data missing required columns: {missing}")
        return df

    def get_price(
        self,
        asset_id: str,
        date: pd.Timestamp,
        field: Literal["adj_close", "adj_vwap", "adj_open", "adj_high", "adj_low"] = "adj_vwap",
    ) -> float | None:
        """Return a single price or None if unavailable."""
        try:
            return float(self._price_index.loc[(asset_id, date.normalize()), field])
        except KeyError:
            return None

    def get_prices(
        self,
        asset_ids: list[str],
        date: pd.Timestamp,
        field: Literal["adj_close", "adj_vwap", "adj_open", "adj_high", "adj_low"] = "adj_vwap",
    ) -> pd.Series:
        """Return prices for multiple assets on a single date."""
        date = date.normalize()
        idx = pd.MultiIndex.from_product([asset_ids, [date]], names=["asset_id", "date"])
        subset = self._price_index.reindex(idx)
        prices = subset[field].droplevel("date")
        prices.index.name = "asset_id"
        return prices

    def get_returns(
        self,
        asset_ids: list[str],
        start: pd.Timestamp,
        end: pd.Timestamp,
        field: Literal["adj_close", "adj_vwap"] = "adj_vwap",
    ) -> pd.DataFrame:
        """Return a T x n DataFrame of daily returns over [start, end]."""
        start = start.normalize()
        end = end.normalize()
        mask = (self.price_df["date"] >= start) & (self.price_df["date"] <= end)
        sub = self.price_df.loc[mask, ["asset_id", "date", field]]
        pivot = sub.pivot(index="date", columns="asset_id", values=field)
        pivot = pivot.reindex(columns=asset_ids)
        returns = pivot.pct_change().dropna(how="all")
        return returns

    def get_trade_date_prices(
        self,
        asset_ids: list[str],
        trade_date: pd.Timestamp,
        field: Literal["adj_close", "adj_vwap"] = "adj_vwap",
    ) -> pd.Series:
        """Return execution prices for a trade date (T+1 convention entry point)."""
        return self.get_prices(asset_ids, trade_date, field=field)

    def available_dates(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(pd.to_datetime(self.price_df["date"].unique())).sort_values()

    def __repr__(self) -> str:  # pragma: no cover
        return f"PriceLoader(rows={len(self.price_df)}, assets={self.price_df['asset_id'].nunique()}, dates={self.available_dates()[0].date()}~{self.available_dates()[-1].date()})"
