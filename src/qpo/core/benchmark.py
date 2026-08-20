"""Benchmark interface."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class Benchmark(ABC):
    """Abstract benchmark provider."""

    @abstractmethod
    def get_weights(self, date: pd.Timestamp, asset_ids: list[str] | None = None) -> pd.Series:
        """Return benchmark weights for the given date."""
        ...

    @abstractmethod
    def get_expected_returns(
        self,
        date: pd.Timestamp,
        window: int = 252,
    ) -> pd.Series:
        """Return per-asset expected returns (annualized). Optional."""
        ...


class IndexBenchmark(Benchmark):
    """Benchmark backed by an index membership loader."""

    def __init__(self, loader):
        self.loader = loader

    def get_weights(self, date: pd.Timestamp, asset_ids: list[str] | None = None) -> pd.Series:
        return self.loader.get_weights(date, asset_ids=asset_ids)

    def get_expected_returns(
        self,
        date: pd.Timestamp,
        window: int = 252,
    ) -> pd.Series:
        # Placeholder: not used by default objectives.
        return pd.Series(dtype=float)
