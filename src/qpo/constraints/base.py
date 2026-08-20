"""Constraint base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import cvxpy as cp

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle
    from qpo.core.problem import Problem


class Constraint(ABC):
    """Base class for portfolio constraints."""

    name: str = "constraint"
    hard: bool = True

    @abstractmethod
    def build(
        self,
        data_bundle: "DataBundle",
        w: cp.Variable,
        problem: "Problem",
    ) -> list[cp.Constraint]:
        """Return a list of cvxpy constraints."""
        ...
