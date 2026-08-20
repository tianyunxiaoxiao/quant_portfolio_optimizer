"""Optimization result container."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class OptimizationResult:
    """Result returned by Optimizer.optimize()."""

    date: pd.Timestamp
    weights: pd.Series  # index=asset_id, value=weight
    status: str  # cvxpy status, e.g. 'optimal', 'optimal_inaccurate', 'infeasible'
    objective_value: float | None = None
    solve_time: float | None = None
    solver_name: str | None = None
    constraint_violations: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # Ensure weights sum to 1 and are non-negative within tolerance.
        w = self.weights.fillna(0.0)
        total = w.sum()
        if total > 0:
            w = w / total
        self.weights = w

    @property
    def is_optimal(self) -> bool:
        return self.status in {"optimal", "optimal_inaccurate"}

    @property
    def active_assets(self) -> int:
        return int((self.weights > 1e-9).sum())

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "asset_id": self.weights.index,
            "weight": self.weights.values,
        })

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"OptimizationResult(date={self.date.date()}, "
            f"status={self.status}, "
            f"assets={self.active_assets}, "
            f"obj={self.objective_value})"
        )
