"""Per-asset weight bounds."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class BoundsConstraint(Constraint):
    """Per-asset weight bounds with optional wildcard default."""

    name = "bounds"

    def __init__(
        self,
        bounds: dict[str, tuple[float | None, float | None]],
        default: tuple[float | None, float | None] = (0.0, None),
    ):
        """Initialize bounds.

        Args:
            bounds: Mapping from asset_id or '*' to (lower, upper). None means no bound.
            default: Default bounds for assets not explicitly listed and not covered by '*'.
        """
        self.bounds = bounds
        self.default = default

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        universe = data_bundle.universe
        n = len(universe)

        lowers = np.full(n, -np.inf, dtype=float)
        uppers = np.full(n, np.inf, dtype=float)

        # Apply default first.
        default_lower, default_upper = self.default
        if default_lower is not None:
            lowers[:] = default_lower
        if default_upper is not None:
            uppers[:] = default_upper

        # Apply wildcard if present.
        if "*" in self.bounds:
            star_lower, star_upper = self.bounds["*"]
            if star_lower is not None:
                lowers[:] = star_lower
            if star_upper is not None:
                uppers[:] = star_upper

        # Apply specific asset bounds.
        asset_to_idx = {asset: i for i, asset in enumerate(universe)}
        for asset, (lo, hi) in self.bounds.items():
            if asset == "*":
                continue
            if asset not in asset_to_idx:
                continue
            idx = asset_to_idx[asset]
            if lo is not None:
                lowers[idx] = lo
            if hi is not None:
                uppers[idx] = hi

        # Vectorized form: two indexed vector constraints instead of 2n scalar
        # rows. The scalar form dominated CVXPY canonicalization time (~4s for
        # a 5k universe). Lower bounds <= 0 are dropped because the weight
        # variable is already declared nonneg in Problem.
        constraints: list[cp.Constraint] = []
        lo_mask = np.isfinite(lowers) & (lowers > 0.0)
        if lo_mask.any():
            lo_idx = np.flatnonzero(lo_mask)
            constraints.append(w[lo_idx] >= lowers[lo_idx])
        hi_mask = np.isfinite(uppers)
        if hi_mask.any():
            hi_idx = np.flatnonzero(hi_mask)
            constraints.append(w[hi_idx] <= uppers[hi_idx])
        return constraints
