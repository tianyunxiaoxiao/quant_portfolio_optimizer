"""Industry weight constraints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class IndustryConstraint(Constraint):
    """Constraint on total weight per industry, optionally relative to benchmark."""

    name = "industry"

    def __init__(
        self,
        industries: str | list[str] | None = None,
        exclude: list[str] | None = None,
        lower_limit: float | None = None,
        upper_limit: float | None = None,
        relative: bool = False,
        hard: bool = True,
    ):
        if isinstance(industries, str):
            industries = [industries]
        self.industries = industries
        self.exclude = set(exclude or [])
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.relative = relative
        self.hard = hard

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        if data_bundle.industry is None:
            raise ValueError("IndustryConstraint requires industry data in DataBundle")

        universe = data_bundle.universe
        industry = data_bundle.industry.reindex(universe)
        industries = self.industries
        if industries is None:
            industries = [i for i in industry.dropna().unique() if i not in self.exclude]
            if not industries:
                raise ValueError("IndustryConstraint found no classified industries")
        else:
            available = set(industry.dropna().unique())
            missing = [name for name in industries if name not in available]
            if missing:
                raise ValueError(
                    f"IndustryConstraint industries not present in universe: {missing[:10]}"
                )

        bm = data_bundle.benchmark_weights
        constraints: list[cp.Constraint] = []

        for ind in industries:
            mask = (industry == ind).fillna(False).to_numpy()
            ind_weight = w[mask] @ np.ones(mask.sum())

            if self.relative:
                if bm is None:
                    raise ValueError("Relative industry constraint requires a benchmark")
                bm_weight = float(bm.reindex(universe).fillna(0.0)[mask].sum())
                lo = bm_weight + self.lower_limit if self.lower_limit is not None else None
                hi = bm_weight + self.upper_limit if self.upper_limit is not None else None
            else:
                lo = self.lower_limit
                hi = self.upper_limit

            if lo is not None:
                constraints.append(ind_weight >= lo)
            if hi is not None:
                constraints.append(ind_weight <= hi)

        return constraints
