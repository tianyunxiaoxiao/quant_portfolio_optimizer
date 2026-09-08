"""Transaction cost model."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

import pandas as pd


@dataclass
class CostConfig:
    """Fixed or time-varying transaction cost configuration."""

    commission_rate: float = 0.0003  # 0.03% default
    commission_min: float = 5.0
    stamp_duty_rate: float | None = None  # None = use official schedule
    transfer_fee_rate: float | None = None  # None = use official schedule
    slippage_bps: float = 0.0  # additional slippage in basis points


class CostModel:
    """A股交易成本模型（与既有 qbt 系统保持一致）。"""

    def __init__(self, config: CostConfig | None = None):
        self.config = config or CostConfig()

    def _stamp_duty(self, trade_date: pd.Timestamp) -> float:
        """印花税率：2023-08-28 前 0.1%，之后 0.05%，仅卖出收取。"""
        if self.config.stamp_duty_rate is not None:
            return self.config.stamp_duty_rate
        cutoff = pd.Timestamp("2023-08-28")
        return 0.001 if trade_date < cutoff else 0.0005

    def _transfer_fee(self, trade_date: pd.Timestamp) -> float:
        """过户费率：2022-04-29 前 0.002%，之后 0.001%，双向收取。"""
        if self.config.transfer_fee_rate is not None:
            return self.config.transfer_fee_rate
        cutoff = pd.Timestamp("2022-04-29")
        return 0.00002 if trade_date < cutoff else 0.00001

    def calculate(
        self,
        trade_date: pd.Timestamp,
        asset_id: str,
        direction: Literal["buy", "sell"],
        quantity: int,
        price: float,
    ) -> dict[str, float]:
        """Return a cost breakdown for a single trade."""
        amount = quantity * price
        commission = max(amount * self.config.commission_rate, self.config.commission_min)

        stamp = 0.0
        if direction == "sell":
            stamp = amount * self._stamp_duty(trade_date)

        transfer = amount * self._transfer_fee(trade_date)
        # Slippage is realized inside the execution price (the engine marks
        # buys up and sells down); charging it here as a fee as well would
        # double-count it (#29).  The row is kept for schema stability.
        slippage = 0.0

        total_cost = commission + stamp + transfer + slippage
        return {
            "asset_id": asset_id,
            "direction": direction,
            "quantity": quantity,
            "price": price,
            "amount": amount,
            "commission": commission,
            "stamp_duty": stamp,
            "transfer_fee": transfer,
            "slippage": slippage,
            "total_cost": total_cost,
        }

    def apply_slippage(self, price: float, direction: Literal["buy", "sell"] = "buy") -> float:
        """Directional slippage on the execution price: buys up, sells down."""
        slip = self.config.slippage_bps / 10_000
        return price * (1 + slip) if direction == "buy" else price * (1 - slip)
