"""Mean-variance objective."""

from __future__ import annotations

from typing import TYPE_CHECKING

import cvxpy as cp
import numpy as np

from qpo.objectives.base import Objective
from qpo.risk.barra_risk import barra_variance_expression, clip_psd
from qpo.risk.covariance import align_and_validate_covariance
from qpo.risk.expected_returns import MEAN_SOURCES, apply_mean_fallback

if TYPE_CHECKING:
    from qpo.data.loader import DataBundle


class MeanVarianceObjective(Objective):
    """Maximize w^T mu - lambda * w^T Sigma w.

    The mean ``mu`` is selected by ``mean_source``:

    - ``"alpha"`` (default, legacy behavior): the transformed factor score.
    - ``"historical"`` / ``"factor_model"``: annualized expected returns
      attached to the bundle by the engine (see
      ``qpo.risk.expected_returns``); NaN entries are filled per
      ``mean_fallback`` ("median" = cross-sectional median of well-observed
      assets, "zero" = conservative 0).

    When the bundle carries a Barra structured risk model the variance is
    written in factor form (cheap for large universes); otherwise the dense
    covariance matrix is used.
    """

    name = "mean_variance"

    def __init__(
        self,
        risk_aversion: float = 1.0,
        mean_source: str = "alpha",
        mean_fallback: str = "median",
    ):
        if not np.isfinite(risk_aversion) or risk_aversion < 0:
            raise ValueError("risk_aversion must be a finite non-negative number")
        if mean_source not in MEAN_SOURCES:
            raise ValueError(f"mean_source must be one of {MEAN_SOURCES}, got {mean_source!r}")
        self.risk_aversion = float(risk_aversion)
        self.mean_source = mean_source
        self.mean_fallback = mean_fallback

    def _mean_vector(self, data_bundle: "DataBundle") -> np.ndarray:
        universe = data_bundle.universe
        if self.mean_source == "alpha":
            return data_bundle.alpha.reindex(universe).fillna(0.0).to_numpy()
        if data_bundle.expected_returns is None:
            raise ValueError(
                f"MeanVarianceObjective(mean_source={self.mean_source!r}) requires "
                "expected_returns in DataBundle (attach it in the engine)"
            )
        expected = apply_mean_fallback(
            data_bundle.expected_returns.reindex(universe),
            fallback=self.mean_fallback,
        )
        return expected.to_numpy()

    def build(self, data_bundle: DataBundle, w: cp.Variable) -> cp.Expression:
        universe = data_bundle.universe
        alpha = self._mean_vector(data_bundle)

        if data_bundle.barra_risk is not None:
            variance = barra_variance_expression(data_bundle.barra_risk, universe, w)
            return w @ alpha - self.risk_aversion * variance

        if data_bundle.covariance_matrix is None:
            raise ValueError("MeanVarianceObjective requires covariance_matrix in DataBundle")
        cov = align_and_validate_covariance(data_bundle.covariance_matrix, universe)
        Sigma_pd = clip_psd(cov.to_numpy())

        return w @ alpha - self.risk_aversion * cp.quad_form(w, Sigma_pd)

    def sense(self) -> str:
        return "max"
