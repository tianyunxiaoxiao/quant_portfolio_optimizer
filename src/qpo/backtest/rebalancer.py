"""Rebalance schedule generation."""

from __future__ import annotations

from typing import Literal

import pandas as pd

from qpo.data.calendar import TradingCalendar


class Rebalancer:
    """Generate rebalance dates from a calendar and frequency."""

    def __init__(
        self,
        calendar: TradingCalendar,
        frequency: Literal["daily", "weekly", "monthly", "quarterly"] = "monthly",
        anchor: str = "end",  # 'end' uses last trading day of period
    ):
        self.calendar = calendar
        self.frequency = frequency
        self.anchor = anchor

    def get_rebalance_dates(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.DatetimeIndex:
        """Return rebalance dates in [start, end]."""
        start = start.normalize()
        end = end.normalize()
        trading_days = self.calendar.get_trading_days(start, end)

        if self.frequency == "daily":
            return trading_days

        df = pd.DataFrame({"date": trading_days})
        df["year"] = df["date"].dt.year
        df["month"] = df["date"].dt.month

        if self.frequency == "monthly":
            group_keys = ["year", "month"]
        elif self.frequency == "quarterly":
            df["quarter"] = df["date"].dt.quarter
            group_keys = ["year", "quarter"]
        elif self.frequency == "weekly":
            iso = df["date"].dt.isocalendar()
            df["iso_year"] = iso.year
            df["year_week"] = iso.week.astype(str)
            group_keys = ["iso_year", "year_week"]
        else:
            raise ValueError(f"Unsupported frequency: {self.frequency}")

        if self.anchor == "end":
            rebalance_dates = df.groupby(group_keys)["date"].max()
        else:
            rebalance_dates = df.groupby(group_keys)["date"].min()
        return pd.DatetimeIndex(rebalance_dates.sort_values().values)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Rebalancer(frequency={self.frequency}, anchor={self.anchor})"
