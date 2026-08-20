"""Portfolio account state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class Portfolio:
    """Track cash and share holdings for a strategy account."""

    initial_cash: float = 100_000_000.0
    cash: float = 100_000_000.0
    holdings: dict[str, int] = field(default_factory=dict)
    last_prices: dict[str, float] = field(default_factory=dict)
    date: pd.Timestamp | None = None

    def market_value(self, prices: pd.Series | None = None) -> float:
        """Total market value = cash + sum(shares * price)."""
        if prices is None:
            prices = pd.Series(self.last_prices)
        mv = self.cash
        for asset, qty in self.holdings.items():
            p = prices.get(asset, self.last_prices.get(asset, 0.0))
            if pd.isna(p):
                p = self.last_prices.get(asset, 0.0)
            mv += qty * p
        return mv

    def weights(self, prices: pd.Series | None = None) -> pd.Series:
        """Current portfolio weights over total market value."""
        total = self.market_value(prices)
        if total == 0:
            return pd.Series(dtype=float)
        weights = {}
        for asset, qty in self.holdings.items():
            p = prices.get(asset, self.last_prices.get(asset, 0.0)) if prices is not None else self.last_prices.get(asset, 0.0)
            if pd.isna(p):
                p = self.last_prices.get(asset, 0.0)
            weights[asset] = qty * p / total
        return pd.Series(weights)

    def update_prices(self, prices: pd.Series) -> None:
        """Record latest prices for valuation."""
        self.last_prices.update(prices.dropna().to_dict())

    def execute_trade(
        self,
        asset_id: str,
        direction: str,
        quantity: int,
        price: float,
        costs: dict[str, float],
    ) -> None:
        """Apply a trade to holdings and cash."""
        amount = quantity * price
        total_cost = costs["total_cost"]
        if direction == "buy":
            self.cash -= (amount + total_cost)
            self.holdings[asset_id] = self.holdings.get(asset_id, 0) + quantity
        else:
            self.cash += (amount - total_cost)
            self.holdings[asset_id] = self.holdings.get(asset_id, 0) - quantity
            if self.holdings[asset_id] == 0:
                del self.holdings[asset_id]
        self.last_prices[asset_id] = price

    def to_series(self) -> pd.Series:
        """Current holdings as a Series indexed by asset_id."""
        return pd.Series(self.holdings)

    def __repr__(self) -> str:  # pragma: no cover
        return f"Portfolio(cash={self.cash:,.2f}, holdings={len(self.holdings)}, date={self.date})"
