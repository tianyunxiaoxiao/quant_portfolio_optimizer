"""Trading calendar utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class TradingCalendar:
    """Point-in-time trading calendar backed by a date series."""

    def __init__(self, dates: pd.DatetimeIndex):
        if not isinstance(dates, pd.DatetimeIndex):
            dates = pd.DatetimeIndex(pd.to_datetime(dates))
        self.dates = dates.sort_values().drop_duplicates()
        self._date_set = set(self.dates)

    @classmethod
    def from_parquet(cls, path: str | Path, column: str = "date") -> "TradingCalendar":
        df = pd.read_parquet(path)
        if column not in df.columns:
            raise ValueError(f"Calendar column '{column}' not found in {path}; columns: {df.columns.tolist()}")
        dates = pd.DatetimeIndex(pd.to_datetime(df[column].drop_duplicates()))
        return cls(dates)

    def is_trading_day(self, date: pd.Timestamp) -> bool:
        return date.normalize() in self._date_set

    def next_trading_day(self, date: pd.Timestamp) -> pd.Timestamp:
        """Return the next trading day strictly after *date*."""
        norm = date.normalize()
        future = self.dates[self.dates > norm]
        if len(future) == 0:
            raise ValueError(f"No trading day after {date.date()}")
        return future[0]

    def previous_trading_day(self, date: pd.Timestamp) -> pd.Timestamp:
        """Return the previous trading day strictly before *date*."""
        norm = date.normalize()
        past = self.dates[self.dates < norm]
        if len(past) == 0:
            raise ValueError(f"No trading day before {date.date()}")
        return past[-1]

    def get_trading_days(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
        """Return all trading days in [start, end]."""
        mask = (self.dates >= start.normalize()) & (self.dates <= end.normalize())
        return self.dates[mask]

    def shift(self, date: pd.Timestamp, n: int) -> pd.Timestamp:
        """Shift *n* trading days forward (n>0) or backward (n<0)."""
        idx = self.dates.get_indexer([date.normalize()])
        if idx[0] == -1:
            raise ValueError(f"{date.date()} is not a trading day")
        target = idx[0] + n
        if target < 0 or target >= len(self.dates):
            raise ValueError(f"Cannot shift {n} trading days from {date.date()}")
        return self.dates[target]

    def __repr__(self) -> str:  # pragma: no cover
        return f"TradingCalendar({self.dates[0].date()}~{self.dates[-1].date()}, n={len(self.dates)})"
