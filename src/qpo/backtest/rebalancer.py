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
        """Return rebalance dates in [start, end].

        Anchors are the calendar's last (``anchor="end"``) or first trading
        day of each period, NOT the window's last day of the period group
        (#33 / §10.1 "每月最后交易日"): a trailing partial period has its true
        period end beyond ``end`` and must not manufacture an off-schedule
        anchor whose T+1 could never execute inside the window.  Interior
        periods are unaffected — their true end lies inside the window and
        coincides with the old group-max/min.
        """
        start = start.normalize()
        end = end.normalize()
        trading_days = self.calendar.get_trading_days(start, end)

        if self.frequency == "daily":
            return trading_days

        df = pd.DataFrame({"date": trading_days})
        df["year"] = df["date"].dt.year
        if self.frequency == "monthly":
            df["month"] = df["date"].dt.month
            periods = df[["year", "month"]].drop_duplicates().itertuples(index=False)
            bounds = [
                (
                    pd.Timestamp(year=int(y), month=int(m), day=1),
                    pd.Timestamp(year=int(y), month=int(m), day=1)
                    + pd.offsets.MonthEnd(0),
                )
                for y, m in periods
            ]
        elif self.frequency == "quarterly":
            df["quarter"] = df["date"].dt.quarter
            periods = df[["year", "quarter"]].drop_duplicates().itertuples(index=False)
            bounds = [
                (
                    pd.Timestamp(year=int(y), month=3 * (int(q) - 1) + 1, day=1),
                    pd.Timestamp(year=int(y), month=3 * (int(q) - 1) + 1, day=1)
                    + pd.offsets.QuarterEnd(0),
                )
                for y, q in periods
            ]
        elif self.frequency == "weekly":
            iso = df["date"].dt.isocalendar()
            df["monday"] = df["date"] - pd.to_timedelta(iso.day.astype(int) - 1, unit="D")
            mondays = sorted(pd.DatetimeIndex(df["monday"].unique()))
            bounds = [(m, m + pd.Timedelta(days=6)) for m in mondays]
        else:
            raise ValueError(f"Unsupported frequency: {self.frequency}")

        anchors: list[pd.Timestamp] = []
        for lo, hi in bounds:
            period_days = self.calendar.get_trading_days(lo, hi)
            if len(period_days) == 0:
                continue
            day = period_days[-1] if self.anchor == "end" else period_days[0]
            if start <= day <= end:
                anchors.append(day)
        return pd.DatetimeIndex(sorted(anchors))

    def __repr__(self) -> str:  # pragma: no cover
        return f"Rebalancer(frequency={self.frequency}, anchor={self.anchor})"
