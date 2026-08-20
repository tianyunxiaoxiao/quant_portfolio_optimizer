"""MaxAlpha objective: maximize weighted factor exposure."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np
import pandas as pd

from qpo.objectives.base import Objective

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class MaxAlphaObjective(Objective):
    """Maximize w^T alpha.

    Supports optional transforms to reduce sensitivity to outliers:
    - none: raw alpha
    - rank: rank(alpha)
    - zscore: (alpha - mean) / std
    - minmax: rescale to [0, 1]
    """

    name = "max_alpha"

    def __init__(self, transform: str = "none"):
        if transform not in {"none", "rank", "zscore", "minmax"}:
            raise ValueError(f"Unsupported transform: {transform}")
        self.transform = transform

    def _transform_alpha(self, alpha: pd.Series) -> np.ndarray:
        s = alpha.dropna()
        if s.empty:
            raise ValueError("Alpha series is empty after dropping NaNs")

        if self.transform == "none":
            t = s
        elif self.transform == "rank":
            t = s.rank(method="average")
        elif self.transform == "zscore":
            std = s.std()
            t = (s - s.mean()) / std if std > 0 else s - s.mean()
        elif self.transform == "minmax":
            rng = s.max() - s.min()
            t = (s - s.min()) / rng if rng > 0 else s - s.min()
        else:
            t = s

        return t.reindex(alpha.index).fillna(t.min()).to_numpy()

    def build(self, data_bundle: DataBundle, w: cp.Variable) -> cp.Expression:
        alpha_vec = self._transform_alpha(data_bundle.alpha)
        return w @ alpha_vec

    def sense(self) -> str:
        return "max"
