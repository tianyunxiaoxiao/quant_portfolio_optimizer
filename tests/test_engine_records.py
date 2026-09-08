"""Engine artifact-contract regressions (#28, #29, #30).

Synthetic end-to-end runs over a 3-day calendar with stub loaders/optimizers;
each test drives BacktestEngine.run() through the exact code path the bug
lives in and asserts on the produced records.
"""

from __future__ import annotations

import pandas as pd
import pytest

from qpo.backtest.costs import CostConfig
from qpo.backtest.engine import BacktestConfig, BacktestEngine

DAYS = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])


class _Calendar:
    def __init__(self, days=DAYS):
        self.days = pd.DatetimeIndex(days)

    def get_trading_days(self, start, end):
        d = self.days
        return d[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))]

    def next_trading_day(self, day):
        pos = self.days.get_loc(pd.Timestamp(day))
        if pos + 1 >= len(self.days):
            raise ValueError("beyond calendar")
        return self.days[pos + 1]


class _Prices:
    def get_prices(self, asset_ids, day, field="adj_close"):
        return pd.Series(dtype=float)

    def get_price(self, asset_id, day, field="adj_close"):
        return 10.0


class _Loader:
    calendar = _Calendar()
    barra = None
    prices = _Prices()

    def load(self, date, previous_weights=None):
        return _Bundle(date, previous_weights)


class _Bundle:
    def __init__(self, date, previous_weights=None):
        self.date = date
        self.universe = ["A", "B"]
        self.alpha = pd.Series({"A": 2.0, "B": 1.0})
        self.previous_weights = previous_weights


class _Objective:
    name = "max_alpha"


class _FakeResult:
    is_optimal = True
    status = "optimal"

    def __init__(self, weights):
        self.weights = weights


def _weights(bundle):
    return pd.Series({"A": 0.6, "B": 0.4})


class _OkOptimizer:
    objective = _Objective()
    constraints = []

    def optimize(self, bundle):
        return _FakeResult(_weights(bundle))


class _FailMiddleDayOptimizer(_OkOptimizer):
    def optimize(self, bundle):
        if bundle.date == DAYS[1]:
            raise ValueError("boom: infeasible")
        return _FakeResult(_weights(bundle))


def _config(**kw):
    kw.setdefault("start_date", DAYS[0])
    kw.setdefault("end_date", DAYS[-1])
    kw.setdefault("rebalance_frequency", "daily")
    kw.setdefault("cost_config", CostConfig())
    return BacktestConfig(**kw)


def test_skip_day_writes_single_annotated_row():
    """#28: a skipped rebalance must annotate the day's NAV row, not append a
    second row for the same date (§12 one-row-per-day).  The final calendar
    day carries its own (different) #33 reason — still exactly one row."""
    engine = BacktestEngine(_Loader(), _FailMiddleDayOptimizer(), _config(covariance_method="barra"))
    result = engine.run()
    daily = result.daily_records

    assert list(daily["date"]) == list(DAYS), "one row per trading day exactly"
    assert daily["date"].is_unique
    skip_rows = daily[daily["date"] == DAYS[1]]
    assert len(skip_rows) == 1, "skip day must not duplicate the daily row"
    assert "boom: infeasible" in str(skip_rows.iloc[0]["skip_reason"])
    # The final calendar day is a rebalance that cannot execute T+1 (#33).
    last_row = daily[daily["date"] == DAYS[2]].iloc[0]
    assert "no next trading day" in str(last_row["skip_reason"])
    # Days without skips carry no reason.
    assert daily.loc[daily["date"] == DAYS[0], "skip_reason"].isna().all()
    # pct_change over the records has exactly len(DAYS)-1 returns (no spurious
    # zero-return row between duplicates).
    rets = daily.sort_values("date")["nav"].astype(float).pct_change().dropna()
    assert len(rets) == len(DAYS) - 1


def test_final_calendar_day_rebalance_is_annotated():
    """#33 / §10.4 class 1: a rebalance on the calendar's last day is skipped
    with a recorded reason, not silently dropped."""
    engine = BacktestEngine(_Loader(), _OkOptimizer(), _config(covariance_method="barra"))
    result = engine.run()
    daily = result.daily_records
    assert list(daily["date"]) == list(DAYS)
    last_row = daily[daily["date"] == DAYS[-1]].iloc[0]
    assert "no next trading day" in str(last_row["skip_reason"])
    assert daily.loc[daily["date"] != DAYS[-1], "skip_reason"].isna().all()


def test_clean_run_has_no_skip_column_values():
    """A run whose final day's T+1 falls beyond end_date stays clean: the
    window boundary is not a failure class (§10.4 lists only calendar
    exhaustion), so no skip_reason may appear anywhere."""
    days4 = pd.DatetimeIndex(
        ["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"]
    )

    class _Loader4(_Loader):
        calendar = _Calendar(days4)

    engine = BacktestEngine(
        _Loader4(), _OkOptimizer(), _config(end_date=days4[2], covariance_method="barra")
    )
    result = engine.run()
    daily = result.daily_records
    assert list(daily["date"]) == list(days4[:3])
    if "skip_reason" in daily.columns:
        assert daily["skip_reason"].isna().all()


# --------------------------------------------------------------------- #29
class _PricedStub(_Prices):
    """Constant prices so trades actually execute in the stub run."""

    def get_prices(self, asset_ids, day, field="adj_close"):
        return pd.Series({a: 10.0 for a in asset_ids}, dtype=float)


class _PricedLoader(_Loader):
    prices = _PricedStub()


class _ShiftingOptimizer(_OkOptimizer):
    """0.6/0.4 on the first solve, 0.2/0.8 afterwards -> a sell and a buy."""

    def __init__(self):
        self.calls = 0

    def optimize(self, bundle):
        self.calls += 1
        w = {"A": 0.6, "B": 0.4} if self.calls == 1 else {"A": 0.2, "B": 0.8}
        return _FakeResult(pd.Series(w))


def test_slippage_is_directional_and_charged_once():
    """#29: buys execute at mid*(1+bps), sells at mid*(1-bps) (§10.3), and
    the cost model must not add a slippage fee on top of the price impact."""
    from qpo.backtest.costs import CostModel

    bps = 50.0
    engine = BacktestEngine(
        _PricedLoader(),
        _ShiftingOptimizer(),
        _config(cost_config=CostConfig(slippage_bps=bps), covariance_method="barra"),
    )
    result = engine.run()
    trades = result.trade_records
    assert len(trades) > 0

    buys = trades[trades["direction"] == "buy"]
    sells = trades[trades["direction"] == "sell"]
    assert len(buys) > 0 and len(sells) > 0, "scenario must produce both sides"
    # mid price is 10.0 everywhere in the stub
    assert buys["price"].to_numpy() == pytest.approx([10.0 * (1 + bps / 10_000)] * len(buys))
    assert sells["price"].to_numpy() == pytest.approx([10.0 * (1 - bps / 10_000)] * len(sells))
    # slippage is inside the price, not a fee row
    assert (trades["slippage"] == 0.0).all()
    assert trades["total_cost"].to_numpy() == pytest.approx(
        (trades["commission"] + trades["stamp_duty"] + trades["transfer_fee"]).to_numpy()
    )

    # Cost model alone: bps>0 must not change total_cost vs bps=0.
    base = CostModel(CostConfig(slippage_bps=0.0))
    slip = CostModel(CostConfig(slippage_bps=bps))
    kw = dict(trade_date=DAYS[1], asset_id="A", quantity=1000, price=10.0)
    for direction in ("buy", "sell"):
        assert base.calculate(direction=direction, **kw) == slip.calculate(direction=direction, **kw)

    # Directional helper.
    cm = CostModel(CostConfig(slippage_bps=10.0))
    assert cm.apply_slippage(10.0, "buy") == pytest.approx(10.01)
    assert cm.apply_slippage(10.0, "sell") == pytest.approx(9.99)


def test_zero_slippage_run_is_unchanged():
    """bps=0 keeps buy/sell prices at mid — the default path is bit-identical
    to the historical behaviour."""
    engine = BacktestEngine(
        _PricedLoader(),
        _ShiftingOptimizer(),
        _config(covariance_method="barra"),
    )
    result = engine.run()
    trades = result.trade_records
    assert (trades["price"] == 10.0).all()


# --------------------------------------------------------------------- #30
class _ShrinkingLoader(_PricedLoader):
    """Day 1 universe {A, B}; from day 2 on B has left the universe."""

    def load(self, date, previous_weights=None):
        bundle = _Bundle(date, previous_weights)
        if date != DAYS[0]:
            bundle.universe = ["A"]
        return bundle


class _BuyBOptimizer(_OkOptimizer):
    """First solve holds B; later solves target A only."""

    def __init__(self):
        self.calls = 0

    def optimize(self, bundle):
        self.calls += 1
        w = {"A": 0.5, "B": 0.5} if self.calls == 1 else {"A": 1.0}
        return _FakeResult(pd.Series(w))


def test_universe_exit_holdings_are_sold():
    """#30: a holding that drops out of the universe must be fully sold at
    the T+1 price, not left in the account forever."""
    engine = BacktestEngine(
        _ShrinkingLoader(),
        _BuyBOptimizer(),
        _config(covariance_method="barra"),
    )
    result = engine.run()
    trades = result.trade_records

    sells_b = trades[(trades["asset_id"] == "B") & (trades["direction"] == "sell")]
    assert len(sells_b) == 1, "B must be sold exactly once after leaving the universe"
    # day2 buys B to 50%; day3 (B already exited) sells the whole position
    bought_b = trades[(trades["asset_id"] == "B") & (trades["direction"] == "buy")]
    assert len(bought_b) == 1
    assert sells_b.iloc[0]["quantity"] == bought_b.iloc[0]["quantity"]
    assert sells_b.iloc[0]["price"] == pytest.approx(10.0)  # bps=0 mid price
    # nothing of B remains in the account
    final = result.final_portfolio
    assert final.holdings.get("B", 0) == 0
    assert set(final.holdings) == {"A"}


def test_suspended_exit_stays_held():
    """An exit with no price on the trade date stays held (§10.2: only
    suspension justifies carrying a zero-target position)."""

    class _NoBPrices(_PricedStub):
        def get_prices(self, asset_ids, day, field="adj_close"):
            # B is priced normally except on the exit day (suspended)
            priced = asset_ids if day != DAYS[2] else [a for a in asset_ids if a != "B"]
            return pd.Series({a: 10.0 for a in priced}, dtype=float)

    class _NoBPriceLoader(_ShrinkingLoader):
        prices = _NoBPrices()

    engine = BacktestEngine(_NoBPriceLoader(), _BuyBOptimizer(), _config(covariance_method="barra"))
    result = engine.run()
    sells_b = result.trade_records[
        (result.trade_records["asset_id"] == "B")
        & (result.trade_records["direction"] == "sell")
    ]
    assert len(sells_b) == 0, "unpriced exit must not be force-sold"
    assert result.final_portfolio.holdings.get("B", 0) > 0
