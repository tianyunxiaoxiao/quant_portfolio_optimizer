"""Backtest engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from qpo.backtest.costs import CostConfig, CostModel
from qpo.backtest.portfolio import Portfolio
from qpo.backtest.rebalancer import Rebalancer
from qpo.core.optimizer import Optimizer
from qpo.core.result import OptimizationResult
from qpo.data.loader import DataLoader
from qpo.metrics.performance import compute_metrics
from qpo.risk.barra_risk import BarraRiskModel
from qpo.risk.covariance import CovarianceEstimator
from qpo.risk.expected_returns import (
    MEAN_SOURCES,
    expected_factor_returns,
    factor_model_expected_returns,
    historical_expected_returns,
)


@dataclass
class BacktestConfig:
    """Configuration for the backtest engine."""

    start_date: pd.Timestamp
    end_date: pd.Timestamp
    rebalance_frequency: str = "monthly"
    initial_cash: float = 100_000_000.0
    execution_field: str = "adj_vwap"
    cost_config: CostConfig = field(default_factory=CostConfig)
    covariance_method: str = "ledoit_wolf"  # sample/ledoit_wolf/diagonal/barra
    covariance_lookback: int = 252
    max_volume_pct: float | None = None  # not implemented in MVP
    skip_untradable: bool = True
    # Barra structured-risk estimation (used when covariance_method="barra"
    # or when a RiskBudgetConstraint is configured).
    barra_window: int = 240
    barra_min_obs: int = 60
    # Mean side of MVO: source of expected returns when the objective is
    # mean_variance with mean_source != "alpha".
    #   alpha        -> factor scores (objective handles it, nothing attached)
    #   historical   -> mean of past daily stock returns x 252
    #   factor_model -> X @ (mean of past daily factor returns x 252)
    mean_source: str = "alpha"
    mean_window: int = 240
    mean_min_obs: int = 60


class BacktestEngine:
    """Run a multi-period optimization backtest."""

    def __init__(
        self,
        data_loader: DataLoader,
        optimizer: Optimizer,
        config: BacktestConfig,
    ):
        self.data_loader = data_loader
        self.optimizer = optimizer
        self.config = config
        self.cost_model = CostModel(config.cost_config)
        self.cov_estimator = (
            None
            if config.covariance_method == "barra"
            else CovarianceEstimator(method=config.covariance_method)
        )
        self.barra_model = (
            BarraRiskModel(
                data_loader.barra,
                lambda ids, day: data_loader.get_covariance_returns(
                    ids, day, lookback=config.barra_window
                ),
                window=config.barra_window,
                min_factor_obs=config.barra_min_obs,
                min_specific_obs=config.barra_min_obs,
            )
            if data_loader.barra is not None
            else None
        )
        if config.mean_source not in MEAN_SOURCES:
            raise ValueError(
                f"mean_source must be one of {MEAN_SOURCES}, got {config.mean_source!r}"
            )
        if config.mean_source == "factor_model" and self.barra_model is None:
            raise ValueError('mean_source "factor_model" requires Barra data (--barra-dir)')
        self.rebalancer = Rebalancer(
            calendar=data_loader.calendar,
            frequency=config.rebalance_frequency,
        )

        self.portfolio = Portfolio(initial_cash=config.initial_cash)
        self.daily_records: list[dict[str, Any]] = []
        self.trade_records: list[dict[str, Any]] = []
        self.weight_records: list[dict[str, Any]] = []

    def run(self) -> "BacktestResult":
        rebalance_dates = self.rebalancer.get_rebalance_dates(
            self.config.start_date,
            self.config.end_date,
        )
        if len(rebalance_dates) == 0:
            raise ValueError("No rebalance dates in the specified range")

        all_trading_days = self.data_loader.calendar.get_trading_days(
            self.config.start_date,
            self.config.end_date,
        )

        prev_weights: pd.Series | None = None
        pending_trade: tuple[OptimizationResult, Any, pd.Timestamp] | None = None

        for day in all_trading_days:
            self.portfolio.date = day

            # Execute pending T+1 trade at today's open/vwap.
            if pending_trade is not None:
                result, bundle, trade_date = pending_trade
                if day == trade_date:
                    self._execute_rebalance(result, bundle, trade_date)
                    prev_weights = result.weights
                    pending_trade = None

            # Record end-of-day NAV.
            self._record_daily_nav(day)

            # If today is a rebalance date, compute target weights and schedule T+1 execution.
            if day in rebalance_dates:
                try:
                    trade_date = self.data_loader.calendar.next_trading_day(day)
                except ValueError:
                    # §10.4 failure class 1: a rebalance on the final calendar
                    # day cannot be executed T+1 — record the reason on the
                    # day's NAV row instead of dropping the signal silently
                    # (#33; §15.5 forbids silent skips).
                    self._record_skip(
                        day, day, "no next trading day: rebalance on the final calendar day"
                    )
                    continue
                if trade_date > self.config.end_date:
                    # Window boundary, not a failure class: a signal whose
                    # T+1 falls beyond end_date simply is not part of this
                    # backtest (§10.4 lists only calendar exhaustion).
                    continue

                try:
                    bundle = self.data_loader.load(day, previous_weights=prev_weights)
                except ValueError as exc:
                    self._record_skip(day, trade_date, str(exc))
                    continue

                if self._needs_covariance():
                    try:
                        self._attach_risk(bundle, day)
                    except ValueError as exc:
                        self._record_skip(day, trade_date, f"risk estimation failed: {exc}")
                        continue

                if self._needs_expected_returns():
                    try:
                        self._attach_expected_returns(bundle, day)
                    except ValueError as exc:
                        self._record_skip(day, trade_date, f"expected returns failed: {exc}")
                        continue

                try:
                    result = self.optimizer.optimize(bundle)
                except ValueError as exc:
                    # A single infeasible/failed rebalance must not kill the
                    # whole run: record it and keep the schedule going.
                    self._record_skip(day, trade_date, f"optimization failed: {exc}")
                    continue
                if not result.is_optimal:
                    self._record_skip(day, trade_date, f"optimization failed: {result.status}")
                    continue

                pending_trade = (result, bundle, trade_date)
                self.weight_records.append({
                    "rebalance_date": day,
                    "trade_date": trade_date,
                    **result.weights.to_dict(),
                })

        return BacktestResult(
            config=self.config,
            daily_records=pd.DataFrame(self.daily_records),
            trade_records=pd.DataFrame(self.trade_records),
            weight_records=pd.DataFrame(self.weight_records),
            final_portfolio=self.portfolio,
        )

    def _needs_covariance(self) -> bool:
        """Check if optimizer objective or constraints require covariance."""
        obj_name = self.optimizer.objective.name
        if obj_name in {"min_variance", "mean_variance", "min_tracking_error"}:
            return True
        return any(
            c.name in {"tracking_error", "risk_budget"} for c in self.optimizer.constraints
        )

    def _needs_dense_covariance(self) -> bool:
        """Dense covariance is required by components without a factor form."""
        obj_name = self.optimizer.objective.name
        if obj_name == "min_tracking_error":
            return True
        return any(c.name == "tracking_error" for c in self.optimizer.constraints)

    def _needs_structured_risk(self) -> bool:
        """Barra structured risk is used when selected or when a risk budget
        constraint is configured and a Barra directory is available."""
        if self.barra_model is None:
            return False
        if self.config.covariance_method == "barra":
            return True
        if self.config.mean_source == "factor_model":
            # mu = X f needs the point-in-time exposure snapshot that the
            # Barra risk estimate already produces.
            return True
        return any(c.name == "risk_budget" for c in self.optimizer.constraints)

    def _attach_risk(self, bundle, day: pd.Timestamp) -> None:
        """Estimate and attach risk models for the current rebalance."""
        if self._needs_structured_risk():
            try:
                bundle.barra_risk = self.barra_model.estimate(
                    bundle.universe,
                    day,
                    lag=self.data_loader.barra_exposure_lag,
                )
            except ValueError as exc:
                # With a dense estimator available we can degrade gracefully;
                # otherwise re-raise so run() records an explicit skip reason
                # instead of failing later inside an objective/constraint.
                if self.cov_estimator is None:
                    raise ValueError(
                        f"Barra risk estimation failed and covariance_method="
                        f'"{self.config.covariance_method}" has no dense fallback: {exc}'
                    ) from exc
                bundle.barra_risk = None

        needs_dense = self._needs_dense_covariance() or (
            bundle.barra_risk is None
            and (
                self.optimizer.objective.name in {"min_variance", "mean_variance", "min_tracking_error"}
                or any(c.name == "risk_budget" for c in self.optimizer.constraints)
            )
        )
        if needs_dense and self.cov_estimator is not None:
            try:
                returns = self.data_loader.get_covariance_returns(bundle.universe, day)
                bundle.covariance_matrix = self.cov_estimator.estimate(returns)
            except ValueError:
                bundle.covariance_matrix = None

    def _needs_expected_returns(self) -> bool:
        """True when the mean_variance objective uses a non-alpha mean."""
        return (
            self.config.mean_source != "alpha"
            and getattr(self.optimizer.objective, "mean_source", "alpha") != "alpha"
        )

    def _attach_expected_returns(self, bundle, day: pd.Timestamp) -> None:
        """Attach annualized expected returns for the MVO mean side.

        - ``historical``: mean of past daily stock returns x 252 over
          ``mean_window`` (min ``mean_min_obs`` observations per asset).
        - ``factor_model``: ``mu = X f`` with X the point-in-time exposure
          snapshot already estimated by the Barra risk model and f the
          annualized mean of the vendor's daily factor returns (mirrors the
          reference ``expected_stock_returns_from_factors``).
        """
        source = self.config.mean_source
        if source == "historical":
            returns = self.data_loader.get_covariance_returns(
                bundle.universe, day, lookback=self.config.mean_window
            )
            bundle.expected_returns = historical_expected_returns(
                returns,
                min_obs=self.config.mean_min_obs,
                trading_days_per_year=252,  # iron rule S6: consistent x252
            )
            return

        if source == "factor_model":
            if bundle.barra_risk is None:
                raise ValueError(
                    'mean_source "factor_model" requires a Barra risk estimate '
                    "for this rebalance (none attached)"
                )
            barra = self.data_loader.barra
            factor_returns = barra.get_factor_returns(day, self.config.mean_window)
            f = expected_factor_returns(
                factor_returns,
                min_obs=min(self.config.mean_min_obs, 20),
            )
            bundle.expected_returns = factor_model_expected_returns(
                bundle.barra_risk.exposures, f
            )
            return

        raise ValueError(f"Unknown mean_source: {source!r}")

    def _execute_rebalance(
        self,
        result: OptimizationResult,
        bundle,
        trade_date: pd.Timestamp,
    ) -> None:
        """Convert target weights into share trades with T+1 execution.

        Sells are executed first to free cash; buys are then scaled if necessary
        so that the account does not go negative.
        """
        prices = self.data_loader.prices.get_prices(
            bundle.universe, trade_date, field=self.config.execution_field
        )
        # §10.3: slippage is realized in the execution price only — buys are
        # marked up, sells marked down — and the cost model must not charge
        # it again as a fee (#29).  With slippage_bps = 0 both prices equal
        # the mid price and behaviour is bit-identical to before.
        slip = self.config.cost_config.slippage_bps / 10_000

        total_mv = self.portfolio.market_value(prices)
        target_weights = result.weights.reindex(bundle.universe).fillna(0.0)
        target_values = target_weights * total_mv

        # Build desired trades.
        trades = []
        for asset in bundle.universe:
            mid = prices.get(asset)
            if mid is None or pd.isna(mid):
                continue
            buy_price = mid * (1 + slip)
            sell_price = mid * (1 - slip)
            target_value = target_values.get(asset, 0.0)
            target_shares = int(np.floor(target_value / buy_price / 100) * 100)
            current_shares = self.portfolio.holdings.get(asset, 0)
            delta = target_shares - current_shares
            if delta != 0:
                trades.append({
                    "asset_id": asset,
                    "direction": "buy" if delta > 0 else "sell",
                    "quantity": abs(delta),
                    "price": buy_price if delta > 0 else sell_price,
                })

        # §10.2: holdings that left the universe carry an implicit target
        # weight of zero — sell them in full at the T+1 price so they stop
        # accruing (and diluting) the account (#30).  Names without a price
        # on the trade date (suspended) stay held for the next rebalance.
        exit_assets = [
            a for a in list(self.portfolio.holdings) if a not in target_weights.index
        ]
        if exit_assets:
            exit_prices = self.data_loader.prices.get_prices(
                exit_assets, trade_date, field=self.config.execution_field
            )
            for asset in exit_assets:
                mid = exit_prices.get(asset)
                if mid is None or pd.isna(mid):
                    continue
                trades.append({
                    "asset_id": asset,
                    "direction": "sell",
                    "quantity": abs(self.portfolio.holdings[asset]),
                    "price": mid * (1 - slip),
                })

        # Execute sells first to free cash.
        sell_trades = [t for t in trades if t["direction"] == "sell"]
        buy_trades = [t for t in trades if t["direction"] == "buy"]

        for trade in sell_trades:
            costs = self.cost_model.calculate(
                trade_date=trade_date,
                asset_id=trade["asset_id"],
                direction=trade["direction"],
                quantity=trade["quantity"],
                price=trade["price"],
            )
            self.portfolio.execute_trade(
                asset_id=trade["asset_id"],
                direction=trade["direction"],
                quantity=trade["quantity"],
                price=trade["price"],
                costs=costs,
            )
            self.trade_records.append({
                "rebalance_date": bundle.date,
                "trade_date": trade_date,
                **costs,
            })

        # Scale buys so that cash does not go negative.
        if buy_trades:
            cash_available = self.portfolio.cash
            total_buy_value = sum(t["quantity"] * t["price"] for t in buy_trades)
            # Approximate cost multiplier (commission + transfer fee). Stamp is only on sell.
            multiplier = 1 + self.config.cost_config.commission_rate + 0.00002
            max_spend = cash_available / multiplier
            scale = 1.0 if total_buy_value <= max_spend else max_spend / total_buy_value

            for trade in buy_trades:
                quantity = int(np.floor(trade["quantity"] * scale / 100) * 100)
                if quantity == 0:
                    continue
                costs = self.cost_model.calculate(
                    trade_date=trade_date,
                    asset_id=trade["asset_id"],
                    direction="buy",
                    quantity=quantity,
                    price=trade["price"],
                )
                self.portfolio.execute_trade(
                    asset_id=trade["asset_id"],
                    direction="buy",
                    quantity=quantity,
                    price=trade["price"],
                    costs=costs,
                )
                self.trade_records.append({
                    "rebalance_date": bundle.date,
                    "trade_date": trade_date,
                    **costs,
                })

    def _record_daily_nav(self, day: pd.Timestamp) -> None:
        """Record portfolio NAV for a single trading day."""
        prices = self.data_loader.prices.get_prices(
            list(self.portfolio.holdings.keys()), day, field=self.config.execution_field
        )
        self.portfolio.update_prices(prices)
        nav = self.portfolio.market_value(prices)
        self.daily_records.append({
            "date": day,
            "nav": nav,
            "cash": self.portfolio.cash,
            "holding_count": len(self.portfolio.holdings),
        })

    def _record_skip(self, reb_date: pd.Timestamp, trade_date: pd.Timestamp, reason: str) -> None:
        """Mark the day's existing NAV row with the skip reason (#28).

        ``_record_daily_nav(day)`` has already written exactly one row for
        this trading day (§12: one row per day); appending a second row here
        used to duplicate the date, inserting a spurious 0% return into
        ``pct_change`` and polluting the day count downstream.  Annotate the
        existing row instead; the fallback append only fires if no NAV row
        exists yet (not reachable from the current run loop).
        """
        if self.daily_records and self.daily_records[-1].get("date") == reb_date:
            self.daily_records[-1]["skip_reason"] = reason
            return
        self.daily_records.append({
            "date": reb_date,
            "nav": self.portfolio.market_value(),
            "cash": self.portfolio.cash,
            "holding_count": len(self.portfolio.holdings),
            "skip_reason": reason,
        })


@dataclass
class BacktestResult:
    """Container for backtest outputs."""

    config: BacktestConfig
    daily_records: pd.DataFrame
    trade_records: pd.DataFrame
    weight_records: pd.DataFrame
    final_portfolio: Portfolio

    def save(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        self.daily_records.to_parquet(output_dir / "daily_records.parquet")
        self.trade_records.to_parquet(output_dir / "trade_records.parquet")
        self.weight_records.to_parquet(output_dir / "weight_records.parquet")

    def metrics(self, data_loader: "DataLoader") -> "PerformanceMetrics":
        start = self.daily_records["date"].min()
        end = self.daily_records["date"].max()
        universe = [c for c in self.weight_records.columns if c not in {"rebalance_date", "trade_date"}]
        bm_returns = data_loader.get_benchmark_returns(universe, start, end)
        return compute_metrics(self.daily_records, self.trade_records, bm_returns)

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"BacktestResult(days={len(self.daily_records)}, "
            f"trades={len(self.trade_records)}, "
            f"final_nav={self.final_portfolio.market_value():,.2f})"
        )
