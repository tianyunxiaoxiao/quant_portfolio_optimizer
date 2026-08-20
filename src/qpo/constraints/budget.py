"""Budget constraint: sum of weights equals one."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class BudgetConstraint(Constraint):
    """Enforce sum(w) == 1."""

    name = "budget"

    def __init__(self, target: float = 1.0):
        self.target = target

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        return [cp.sum(w) == self.target]
