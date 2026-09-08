"""Unified data bundle for one optimization date."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from qpo.data.benchmark_loader import BenchmarkLoader
from qpo.data.calendar import TradingCalendar
from qpo.data.factor_values import FactorValues
from qpo.data.prices import PriceLoader

if TYPE_CHECKING:
    from qpo.data.barra import BarraLoader
    from qpo.risk.barra_risk import BarraRiskModelResult


@dataclass
class DataBundle:
    """All data required for a single-period optimization."""

    date: pd.Timestamp
    universe: list[str]
    alpha: pd.Series  # index=asset_id, value=factor score (higher=better)
    prices: pd.Series | None = None  # execution prices for trade_date
    benchmark_weights: pd.Series | None = None  # index=asset_id
    industry: pd.Series | None = None  # index=asset_id, value=industry_name
    style: pd.DataFrame | None = None  # index=asset_id, columns=style_factors
    covariance_matrix: pd.DataFrame | None = None  # index/columns=asset_id
    previous_weights: pd.Series | None = None  # index=asset_id
    # Annualized expected returns (index=asset_id) for the mean side of MVO;
    # attached by the engine when the objective's mean_source is not "alpha".
    expected_returns: pd.Series | None = None
    # Barra v2 data (None when no Barra directory is configured).
    barra_exposures: pd.DataFrame | None = None  # index=asset_id, columns=48 factors
    benchmark_exposures: pd.Series | None = None  # full-benchmark factor exposure
    barra_risk: "BarraRiskModelResult | None" = None  # structured risk model

    def __post_init__(self) -> None:
        if not self.universe:
            raise ValueError("DataBundle universe cannot be empty")
        missing = set(self.alpha.index) - set(self.universe)
        if missing:
            raise ValueError(f"Alpha contains assets not in universe: {list(missing)[:5]}")


class DataLoader:
    """Assemble a DataBundle for a specific optimization date."""

    def __init__(
        self,
        factor_values: FactorValues,
        prices: PriceLoader,
        calendar: TradingCalendar,
        benchmark: BenchmarkLoader | str | None = None,
        benchmark_path: str | Path | None = None,
        industry_path: str | Path | None = None,
        style_path: str | Path | None = None,
        covariance_lookback: int = 252,
        barra: "BarraLoader | None" = None,
        barra_exposure_lag: int = 0,
        barra_require_coverage: bool = True,
    ):
        self.factor_values = factor_values
        self.prices = prices
        self.calendar = calendar
        self.benchmark_path = Path(benchmark_path) if benchmark_path else None
        self.benchmark = self._resolve_benchmark(benchmark)
        self.industry_path = Path(industry_path) if industry_path else None
        self.style_path = Path(style_path) if style_path else None
        self.covariance_lookback = covariance_lookback
        self.barra = barra
        self.barra_exposure_lag = int(barra_exposure_lag)
        self.barra_require_coverage = bool(barra_require_coverage)
        self._industry_df: pd.DataFrame | None = None
        self._style_df: pd.DataFrame | None = None

    def _resolve_benchmark(
        self,
        benchmark: BenchmarkLoader | str | None,
    ) -> BenchmarkLoader | None:
        if benchmark is None:
            return None
        if isinstance(benchmark, BenchmarkLoader):
            return benchmark
        if isinstance(benchmark, str):
            if self.benchmark_path is None:
                raise ValueError("benchmark_path must be provided when benchmark is a string index code")
            return BenchmarkLoader.from_index_membership(self.benchmark_path, benchmark)
        raise ValueError(f"Unsupported benchmark type: {type(benchmark)}")

    def load(self, date: pd.Timestamp, previous_weights: pd.Series | None = None) -> DataBundle:
        date = date.normalize()

        # 1. Factor scores for the date.
        alpha = self.factor_values.get_scores(date)
        if alpha.empty:
            raise ValueError(f"No factor scores available for {date.date()}")

        universe = alpha.index.tolist()

        # 2. Execution prices on the next trading day (T+1).
        trade_date = self.calendar.next_trading_day(date)
        prices = self.prices.get_prices(universe, trade_date, field="adj_vwap")
        # Keep only assets that have prices.
        valid = prices.dropna().index
        if len(valid) == 0:
            raise ValueError(f"No prices available on trade date {trade_date.date()}")

        alpha = alpha.reindex(valid).dropna()
        universe = alpha.index.tolist()
        prices = prices.reindex(universe)

        # 3. Barra exposures (point-in-time snapshot; T-close data used for a
        #    T+1 execution, so lag=0 is already look-ahead safe).
        barra_exposures = None
        benchmark_exposures = None
        if self.barra is not None:
            # Benchmark exposure must aggregate over the FULL membership, so
            # exposures are fetched for the union of universe and benchmark.
            bm_members: list[str] = []
            if self.benchmark is not None:
                bm_members = self.benchmark.get_weights(date).index.tolist()
            wanted = list(dict.fromkeys(universe + bm_members))
            snapshot = self.barra.get_exposures(
                date, asset_ids=wanted, lag=self.barra_exposure_lag
            )
            if self.barra_require_coverage:
                covered = snapshot.index
                universe = [a for a in universe if a in covered]
                if not universe:
                    raise ValueError(f"No universe assets have Barra exposures at {date.date()}")
                alpha = alpha.reindex(universe)
                prices = prices.reindex(universe)
                barra_exposures = snapshot.reindex(universe)
            else:
                barra_exposures = snapshot.reindex(universe).fillna(0.0)
            if self.benchmark is not None:
                benchmark_exposures = self._benchmark_exposure(snapshot, date)

        # 4. Benchmark weights (universe-restricted; used by TE constraints).
        benchmark_weights = None
        if self.benchmark is not None:
            benchmark_weights = self.benchmark.get_weights(date, asset_ids=universe)
            benchmark_weights = benchmark_weights.reindex(universe, fill_value=0.0)
            if benchmark_weights.sum() > 0:
                benchmark_weights = benchmark_weights / benchmark_weights.sum()

        # 5. Industry mapping (point-in-time via asof).
        industry = self._load_industry(date, universe)

        # 6. Style exposures (point-in-time via asof).
        style = self._load_style(date, universe)

        # 7. Covariance matrix placeholder; computed later by CovarianceEstimator.
        covariance_matrix = None

        return DataBundle(
            date=date,
            universe=universe,
            alpha=alpha,
            prices=prices,
            benchmark_weights=benchmark_weights,
            industry=industry,
            style=style,
            covariance_matrix=covariance_matrix,
            previous_weights=previous_weights,
            barra_exposures=barra_exposures,
            benchmark_exposures=benchmark_exposures,
        )

    def _benchmark_exposure(
        self,
        snapshot: pd.DataFrame,
        date: pd.Timestamp,
    ) -> pd.Series | None:
        """Factor exposure of the full benchmark membership (weighted sum).

        Members without a Barra exposure are dropped and the weights of the
        covered members are re-normalized, so neutrality targets the real
        index composition rather than the optimizer universe.
        """
        assert self.benchmark is not None  # caller checks
        weights = self.benchmark.get_weights(date)
        weights = weights[weights > 0]
        covered = weights.index.intersection(snapshot.index)
        if len(covered) == 0:
            return None
        return snapshot.loc[covered].mul(weights.loc[covered] / weights.loc[covered].sum(), axis=0).sum(axis=0)

    def _load_industry(self, date: pd.Timestamp, universe: list[str]) -> pd.Series | None:
        if self.industry_path is None:
            return None
        if self._industry_df is None:
            df = pd.read_parquet(self.industry_path)
            df["date"] = pd.to_datetime(df["date"])
            self._industry_df = df.sort_values("date")
        sub = self._industry_df[self._industry_df["date"] <= date]
        if sub.empty:
            return None
        latest = sub.groupby("asset_id").tail(1).set_index("asset_id")["industry_name"]
        return latest.reindex(universe)

    def _load_style(self, date: pd.Timestamp, universe: list[str]) -> pd.DataFrame | None:
        if self.style_path is None:
            return None
        if self._style_df is None:
            df = pd.read_parquet(self.style_path)
            df["date"] = pd.to_datetime(df["date"])
            self._style_df = df.sort_values("date")
        sub = self._style_df[self._style_df["date"] <= date]
        if sub.empty:
            return None
        pivot = sub.pivot_table(index="asset_id", columns="factor_name", values="value", aggfunc="last")
        return pivot.reindex(universe)

    def get_covariance_returns(
        self,
        asset_ids: list[str],
        end_date: pd.Timestamp,
        lookback: int | None = None,
    ) -> pd.DataFrame:
        """Return daily returns over the lookback window ending at end_date.

        When the calendar has fewer days than the lookback, the window is
        clamped to the first available trading day instead of raising.
        """
        lb = self.covariance_lookback if lookback is None else int(lookback)
        try:
            start_date = self.calendar.shift(end_date, -lb)
        except ValueError:
            start_date = self.calendar.dates[0]
        return self.prices.get_returns(asset_ids, start_date, end_date, field="adj_vwap")

    def get_benchmark_returns(
        self,
        asset_ids: list[str],
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> pd.Series:
        """Return daily benchmark returns over [start, end]."""
        if self.benchmark is None:
            return pd.Series(dtype=float)
        # Reconstruct benchmark weights per day is expensive; approximate using
        # the benchmark membership at start and apply daily price returns.
        weights = self.benchmark.get_weights(start, asset_ids=asset_ids)
        returns = self.prices.get_returns(asset_ids, start, end, field="adj_vwap")
        # Drop assets with zero weight to speed up.
        weights = weights[weights > 0]
        sub_returns = returns[weights.index]
        sub_returns = sub_returns.fillna(0.0)
        bm_returns = sub_returns.mul(weights, axis=1).sum(axis=1)
        return bm_returns

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"DataLoader(factor={self.factor_values.stats.content_hash[:8]}, "
            f"lookback={self.covariance_lookback})"
        )
