"""Barra factor-exposure constraints (industry / style neutrality)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint
from qpo.data.barra import STYLE_FACTORS

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class BarraExposureConstraint(Constraint):
    """Constraint on portfolio exposure to Barra factors.

    With ``relative=True`` the constraint applies to the *active* exposure
    ``(X'w - E_b)``; limits ``(0, 0)`` then give exact factor neutrality.
    This covers both requested formulations:

    - 行业中性: all industry factor dummies with active limits (0, 0);
    - 市值中性: ``factors=["size", "mid_cap"]`` with active limits (0, 0).
    """

    name = "barra_exposure"

    def __init__(
        self,
        factors: str | list[str] | None = None,
        lower_limit: float | None = None,
        upper_limit: float | None = None,
        relative: bool = True,
        hard: bool = True,
        industry_only: bool = False,
    ):
        """Args:
            factors: factor column name(s); ``None`` means every Barra factor
                (or, with ``industry_only=True``, every non-style column).
            lower_limit / upper_limit: exposure bounds. With ``relative=True``
                they bound the active exposure, so (0, 0) is exact neutrality.
            relative: subtract the full-benchmark exposure when True.
            industry_only: with ``factors=None``, restrict to industry dummies
                (every factor not in STYLE_FACTORS), leaving style exposures
                such as size/beta unconstrained.
        """
        if isinstance(factors, str):
            factors = [factors]
        self.factors = factors
        self.lower_limit = lower_limit
        self.upper_limit = upper_limit
        self.relative = relative
        self.hard = hard
        self.industry_only = bool(industry_only)

    @classmethod
    def industry_neutral(
        cls,
        tolerance: float = 0.0,
    ) -> "BarraExposureConstraint":
        """Zero active exposure to every *industry* factor (style factors
        such as size/beta stay unconstrained)."""
        return cls(
            factors=None,
            lower_limit=-tolerance,
            upper_limit=tolerance,
            relative=True,
            industry_only=True,
        )

    @classmethod
    def neutral_styles(
        cls,
        styles: list[str],
        tolerance: float = 0.0,
    ) -> "BarraExposureConstraint":
        """Zero active exposure to the given style factors (e.g. size)."""
        return cls(
            factors=styles,
            lower_limit=-tolerance,
            upper_limit=tolerance,
            relative=True,
        )

    def build(
        self,
        data_bundle: DataBundle,
        w: cp.Variable,
        problem: Problem,
    ) -> list[cp.Constraint]:
        if data_bundle.barra_exposures is None:
            raise ValueError("BarraExposureConstraint requires barra_exposures in DataBundle")
        if self.relative and data_bundle.benchmark_exposures is None:
            raise ValueError("Relative Barra exposure constraint requires a benchmark")
        if self.lower_limit is None and self.upper_limit is None:
            raise ValueError("BarraExposureConstraint needs at least one non-None limit")

        universe = data_bundle.universe
        exposures = data_bundle.barra_exposures.reindex(universe)

        factors = self.factors
        if factors is None:
            factors = list(exposures.columns)
            if self.industry_only:
                factors = [c for c in factors if c not in STYLE_FACTORS]
            if not factors:
                raise ValueError("No Barra factors selected for the constraint")
        missing = [f for f in factors if f not in exposures.columns]
        if missing:
            raise ValueError(f"Barra exposures missing factors: {missing[:5]}")
        selected = exposures[factors]
        if selected.isna().any().any():
            bad_assets = selected.index[selected.isna().any(axis=1)].tolist()
            raise ValueError(f"Barra exposures missing for assets: {bad_assets[:10]}")

        x = selected.to_numpy(dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Barra exposures contain non-finite values")
        portfolio_exposure = w @ x  # k-vector of affine expressions

        if self.relative:
            benchmark = data_bundle.benchmark_exposures.reindex(factors)
            if benchmark.isna().any():
                bad = benchmark.index[benchmark.isna()].tolist()[:5]
                raise ValueError(f"benchmark_exposures missing factors: {bad}")
            portfolio_exposure = portfolio_exposure - benchmark.to_numpy(dtype=float)

        constraints: list[cp.Constraint] = []
        if self.lower_limit is not None:
            constraints.append(portfolio_exposure >= self.lower_limit)
        if self.upper_limit is not None:
            constraints.append(portfolio_exposure <= self.upper_limit)
        return constraints
