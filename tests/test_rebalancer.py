"""Rebalancer period anchoring (#33 / §10.1).

Anchors are the calendar's last trading day of each period — a trailing
partial period (its true end lies beyond the window) must not manufacture an
off-schedule anchor whose T+1 could never execute inside the window.
"""

from __future__ import annotations

import pandas as pd
import pytest

from qpo.backtest.rebalancer import Rebalancer


class _Cal:
    def __init__(self, days):
        self.days = pd.DatetimeIndex(days)

    def get_trading_days(self, start, end):
        d = self.days
        return d[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]


# Calendar deliberately extends beyond every window used below.
CAL = _Cal(
    [
        "2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05",
        "2024-02-01", "2024-02-02",
        "2024-03-04", "2024-03-05", "2024-03-06", "2024-03-07", "2024-03-08",
        "2024-03-11", "2024-03-12",
        "2024-04-01", "2024-04-02", "2024-04-03", "2024-04-09", "2024-04-30",
    ]
)


def _dates(frequency, start, end, anchor="end"):
    return list(
        Rebalancer(calendar=CAL, frequency=frequency, anchor=anchor).get_rebalance_dates(
            pd.Timestamp(start), pd.Timestamp(end)
        )
    )


def test_monthly_anchors_are_true_month_ends():
    # Window ends mid-April: April's last trading day (04-30) is beyond it,
    # so April gets no anchor — the old group-max behaviour would have
    # produced a phantom 2024-04-09 anchor.  March's true end is 03-12
    # (this calendar's last March trading day), inside the window.
    assert _dates("monthly", "2024-01-02", "2024-04-09") == [
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-02-02"),
        pd.Timestamp("2024-03-12"),
    ]


def test_monthly_window_ending_on_month_end_includes_it():
    assert _dates("monthly", "2024-01-02", "2024-04-30")[-1] == pd.Timestamp("2024-04-30")


def test_monthly_start_mid_month_keeps_that_month():
    # January's true end (01-05) is after the window start -> still an anchor.
    assert _dates("monthly", "2024-01-03", "2024-02-02") == [
        pd.Timestamp("2024-01-05"),
        pd.Timestamp("2024-02-02"),
    ]


def test_monthly_window_inside_one_period_has_no_anchor():
    # Entirely before January's true end: no anchor at all (the engine then
    # raises its explicit "No rebalance dates" error instead of running a
    # silently empty schedule).
    assert _dates("monthly", "2024-01-02", "2024-01-04") == []


def test_weekly_anchors_are_true_week_ends():
    # Week of 03-04 ends Friday 03-08 (in window); week of 03-11 has its true
    # end 03-12 beyond the 03-11 window end -> excluded.
    assert _dates("weekly", "2024-03-04", "2024-03-11") == [pd.Timestamp("2024-03-08")]
    assert _dates("weekly", "2024-03-04", "2024-03-12") == [
        pd.Timestamp("2024-03-08"),
        pd.Timestamp("2024-03-12"),
    ]


def test_quarterly_anchors_are_true_quarter_ends():
    # Q1's last calendar trading day is 03-12; ending mid-quarter omits it.
    assert _dates("quarterly", "2024-01-02", "2024-03-06") == []
    assert _dates("quarterly", "2024-01-02", "2024-03-08") == []
    assert _dates("quarterly", "2024-01-02", "2024-03-12") == [pd.Timestamp("2024-03-12")]


def test_daily_is_unchanged():
    days = _dates("daily", "2024-03-04", "2024-03-06")
    assert days == list(CAL.get_trading_days("2024-03-04", "2024-03-06"))


def test_anchor_begin_uses_period_first_trading_day():
    # Anchors must fall inside the window: January's first trading day
    # (01-02) precedes the start and is therefore not an anchor.
    assert _dates("monthly", "2024-01-03", "2024-03-08", anchor="begin") == [
        pd.Timestamp("2024-02-01"),
        pd.Timestamp("2024-03-04"),
    ]


def test_unsupported_frequency_raises():
    with pytest.raises(ValueError, match="Unsupported frequency"):
        _dates("yearly", "2024-01-02", "2024-04-30")
