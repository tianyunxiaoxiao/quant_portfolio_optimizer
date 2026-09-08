"""Expected-return estimators — the *mean* side of mean-variance optimization.

Aligned with the RQOptimizer-style reference implementation
(``参考/barra_optimizer/barra_risk_optimizer.py``):

- ``historical_expected_returns``: annualized mean of past daily stock
  returns over a lookback window (``mean x 252``, iron rule S6).
- ``expected_factor_returns`` + ``factor_model_expected_returns``: map
  expected factor returns through the current exposure snapshot,
  ``mu = X f`` — the direct analogue of the reference's
  ``expected_stock_returns_from_factors`` (there fed by cross-sectionally
  estimated factor returns; here by the vendor's Barra v2 daily factor
  returns, same annualization).

All estimators return **annualized** values indexed by asset_id.  Assets with
insufficient observations are NaN so callers choose an explicit fallback
(see ``MeanVarianceObjective.mean_fallback``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Accepted mean sources for the mean-variance objective.
MEAN_SOURCES = ("alpha", "historical", "factor_model")


def historical_expected_returns(
    returns: pd.DataFrame,
    min_obs: int = 60,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Annualized historical mean return per asset: ``mean(r) x 252``.

    Assets with fewer than ``min_obs`` non-NaN observations are NaN (the
    caller applies the configured fallback), mirroring the min-observation
    discipline used for the Barra specific-variance estimate.
    """
    if returns.empty:
        return pd.Series(dtype=float)
    values = np.asarray(returns, dtype=np.float64)
    valid = ~np.isnan(values)
    count = valid.sum(axis=0)
    clean = np.where(valid, values, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(count > 0, clean.sum(axis=0) / np.maximum(count, 1), np.nan)
    mean = np.where(count >= int(min_obs), mean, np.nan)
    return pd.Series(
        mean * float(trading_days_per_year),
        index=returns.columns,
        name="expected_return",
    )


def expected_factor_returns(
    factor_returns: pd.DataFrame,
    min_obs: int = 20,
    trading_days_per_year: int = 252,
) -> pd.Series:
    """Annualized expected factor returns: ``mean(f_t) x 252`` per factor."""
    if factor_returns.empty:
        return pd.Series(dtype=float)
    count = factor_returns.count()
    if int(count.min()) < int(min_obs):
        raise ValueError(
            f"expected_factor_returns needs >= {min_obs} factor-return "
            f"observations, got {int(count.min())}"
        )
    return (factor_returns.mean() * float(trading_days_per_year)).rename(
        "expected_factor_return"
    )


def factor_model_expected_returns(
    exposures: pd.DataFrame,
    expected_factor_return: pd.Series,
) -> pd.Series:
    """Map expected factor returns into stock expected returns ``mu = X f``.

    Mirrors the reference ``expected_stock_returns_from_factors``: every
    exposure column must have an expected factor return.  Assets with a
    zero-filled exposure row (no Barra coverage) get ``mu = 0``.
    """
    factors = exposures.columns.intersection(expected_factor_return.index)
    if len(factors) != len(exposures.columns):
        missing = exposures.columns.difference(factors).tolist()
        raise ValueError(f"expected_factor_returns is missing factors: {missing}")
    values = exposures.loc[:, factors].astype(float).dot(
        expected_factor_return.loc[factors].astype(float)
    )
    values.name = "expected_return"
    return values


def apply_mean_fallback(
    expected: pd.Series,
    fallback: str = "median",
) -> pd.Series:
    """Fill NaN expected returns with the configured cross-sectional fallback.

    - ``"median"``: cross-sectional median of well-observed assets (same
      discipline as the specific-variance fallback); NaN when nothing valid.
    - ``"zero"``: treat unknown expected returns as 0 (conservative).
    """
    if fallback not in {"median", "zero"}:
        raise ValueError(f"Unknown mean fallback: {fallback!r}")
    expected = pd.to_numeric(expected, errors="coerce").astype(float)
    if fallback == "zero":
        return expected.fillna(0.0)
    valid = expected.dropna()
    if valid.empty:
        return expected.fillna(0.0)
    return expected.fillna(float(valid.median()))
