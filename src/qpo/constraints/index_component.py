"""Index / stock pool / benchmark component weight constraints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class IndexComponentConstraint(Constraint):
    """Limit total weight of assets belonging to an index or custom stock pool."""

    name = "index_component"

    def __init__(
        self,
        index_code: str | list[str] | None = None,
        stock_list: list[str] | None = None,
        lower_limit: float | None = None,
        upper_limit: float | None = None,
        hard: bool = True,
    ):
        self.index_code = index_code
        self.stock_list = set(stock_list or [])
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.hard = hard

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        universe = data_bundle.universe

        if self.stock_list:
            members = self.stock_list
        elif self.index_code and data_bundle.benchmark_weights is not None:
            bm = data_bundle.benchmark_weights
            if isinstance(self.index_code, str):
                members = set(bm[bm > 0].index.tolist())
            else:
                # Multiple index codes not supported via benchmark weights alone;
                # treat as union of positive-weight assets.
                members = set(bm[bm > 0].index.tolist())
        else:
            raise ValueError(
                "IndexComponentConstraint requires stock_list or a benchmark with index_code"
            )

        mask = np.array([asset in members for asset in universe], dtype=bool)
        if not mask.any():
            raise ValueError(
                "IndexComponentConstraint has no members in the optimization universe"
            )

        pool_weight = w[mask] @ np.ones(mask.sum())
        constraints: list[cp.Constraint] = []
        if self.lower_limit is not None:
            constraints.append(pool_weight >= self.lower_limit)
        if self.upper_limit is not None:
            constraints.append(pool_weight <= self.upper_limit)
        return constraints
