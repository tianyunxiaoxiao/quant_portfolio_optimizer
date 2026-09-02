"""Style factor exposure constraints."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.constraints.base import Constraint

if TYPE_CHECKING:
    from qpo.core.problem import Problem
    from qpo.data.loader import DataBundle


class StyleConstraint(Constraint):
    """Constraint on portfolio style exposure, optionally relative to benchmark."""

    name = "style"

    def __init__(
        self,
        styles: str | list[str] | None = None,
        exclude: list[str] | None = None,
        lower_limit: float | None = None,
        upper_limit: float | None = None,
        relative: bool = False,
        hard: bool = True,
    ):
        if isinstance(styles, str):
            styles = [styles]
        self.styles = styles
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
        if data_bundle.style is None:
            raise ValueError("StyleConstraint requires style data in DataBundle")

        universe = data_bundle.universe
        style_df = data_bundle.style.reindex(universe)
        styles = self.styles
        if styles is None:
            styles = [c for c in style_df.columns if c not in self.exclude]
            if not styles:
                raise ValueError("StyleConstraint found no style factors")
        missing = [style for style in styles if style not in style_df.columns]
        if missing:
            raise ValueError(f"StyleConstraint factors not present: {missing[:10]}")
        selected = style_df[styles]
        if selected.isna().any().any():
            bad_assets = selected.index[selected.isna().any(axis=1)].tolist()
            raise ValueError(
                f"StyleConstraint has missing exposures for assets: {bad_assets[:10]}"
            )

        bm = data_bundle.benchmark_weights
        constraints: list[cp.Constraint] = []

        for style in styles:
            exposure_vec = style_df[style].to_numpy()
            exposure = w @ exposure_vec

            if self.relative:
                if bm is None:
                    raise ValueError("Relative style constraint requires a benchmark")
                bm_vec = bm.reindex(universe).fillna(0.0).to_numpy()
                bm_exposure = float(bm_vec @ exposure_vec)
                lo = bm_exposure + self.lower_limit if self.lower_limit is not None else None
                hi = bm_exposure + self.upper_limit if self.upper_limit is not None else None
            else:
                lo = self.lower_limit
                hi = self.upper_limit

            if lo is not None:
                constraints.append(exposure >= lo)
            if hi is not None:
                constraints.append(exposure <= hi)

        return constraints
