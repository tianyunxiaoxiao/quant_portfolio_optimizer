"""Objective function base class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import cvxpy as cp

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class Objective(ABC):
    """Base class for portfolio optimization objectives."""

    name: str = "objective"

    @abstractmethod
    def build(self, data_bundle: "DataBundle", w: cp.Variable) -> cp.Expression:
        """Return a cvxpy expression to be maximized or minimized."""
        ...

    @abstractmethod
    def sense(self) -> str:
        """'max' or 'min'."""
        ...
