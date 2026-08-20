"""Turnover constraint with linearization."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class TurnoverConstraint(Constraint):
    """Limit sum of absolute weight changes from previous holdings."""

    name = "turnover"

    def __init__(self, upper_limit: float, hard: bool = True):
        self.upper_limit = upper_limit
        self.hard = hard

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        if data_bundle.previous_weights is None:
            raise ValueError("TurnoverConstraint requires previous_weights in DataBundle")

        universe = data_bundle.universe
        prev = data_bundle.previous_weights.reindex(universe).fillna(0.0).to_numpy()

        n = len(universe)
        u = cp.Variable(n, nonneg=True)
        v = cp.Variable(n, nonneg=True)

        constraints = [
            w - prev == u - v,
            cp.sum(u + v) <= self.upper_limit,
        ]
        return constraints
