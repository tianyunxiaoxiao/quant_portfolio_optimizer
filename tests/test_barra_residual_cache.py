"""Vectorized monthly residual cache vs the old per-date streaming semantics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qpo.risk.barra_risk import BarraRiskModel

FACTORS = ["f1", "f2"]
DATES = pd.DatetimeIndex(
    ["2024-01-30", "2024-01-31", "2024-02-01", "2024-02-02"]
)


def _exposure_frame(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    data = [
        {"date": pd.Timestamp(d), "asset_id": a, "f1": x, "f2": y}
        for d, a, x, y in rows
    ]
    df = pd.DataFrame(data)
    return df.sort_values(["date", "asset_id"], kind="stable").reset_index(drop=True)


class FakeBarra:
    """Minimal BarraLoader stand-in exposing what the residual path uses."""

    factor_columns = FACTORS

    def __init__(self):
        self.months = {
            (2024, 1): _exposure_frame(
                [
                    ("2024-01-30", "A", 1.0, 0.5),
                    ("2024-01-30", "B", -0.5, 1.0),
                    ("2024-01-31", "A", 1.1, 0.4),
                    ("2024-01-31", "B", -0.6, 0.9),
                ]
            ),
            (2024, 2): _exposure_frame(
                [
                    ("2024-02-01", "A", 0.9, 0.6),
                    ("2024-02-01", "B", -0.4, 1.1),
                    ("2024-02-01", "C", 0.2, 0.3),
                    ("2024-02-02", "A", 1.0, 0.5),
                    ("2024-02-02", "B", -0.5, 1.0),
                    ("2024-02-02", "C", 0.1, 0.2),
                ]
            ),
        }

    def _load_month(self, year: int, month: int) -> pd.DataFrame:
        return self.months[(year, month)]


FACTOR_RETURNS = pd.DataFrame(
    {
        "f1": [0.01, 0.00, -0.01, 0.02],
        "f2": [-0.02, 0.01, 0.02, 0.00],
    },
    index=DATES,
)

# Stock returns intentionally cover only A and B; C lives in the exposure
# partitions but not in this frame, exercising the returns_getter fetch path.
STOCK_RETURNS = pd.DataFrame(
    {
        "A": [0.02, 0.03, 0.01, -0.01],
        "B": [0.01, 0.005, 0.02, 0.03],
    },
    index=DATES,
)

EXTRA_RETURNS = pd.DataFrame(
    {"C": [np.nan, np.nan, 0.015, 0.025]},
    index=DATES,
)


def _reference_specific_variance(asset_ids, trading_days=252):
    """The old streaming algorithm, reimplemented here as ground truth."""
    loader = FakeBarra()
    count = {a: 0 for a in asset_ids}
    ssum = {a: 0.0 for a in asset_ids}
    ssum_sq = {a: 0.0 for a in asset_ids}
    all_returns = pd.concat([STOCK_RETURNS, EXTRA_RETURNS], axis=1)
    for date in DATES:
        f = FACTOR_RETURNS.loc[date]
        month = loader._load_month(date.year, date.month)
        panel = month.loc[month["date"] == date].set_index("asset_id")
        panel = panel.reindex(index=asset_ids)
        x = panel[FACTORS].to_numpy(dtype=float)
        r = all_returns.loc[date].reindex(asset_ids).to_numpy(dtype=float)
        eps = r - x @ f.to_numpy(dtype=float)
        for asset, e in zip(asset_ids, eps):
            if np.isnan(e):
                continue
            count[asset] += 1
            ssum[asset] += e
            ssum_sq[asset] += e**2
    variance = {}
    for a in asset_ids:
        if count[a] > 1:
            variance[a] = (
                (ssum_sq[a] - ssum[a] ** 2 / count[a]) / (count[a] - 1) * trading_days
            )
        else:
            variance[a] = np.nan
    return variance, count


def _model_and_getter():
    calls = []

    def returns_getter(ids, day):
        calls.append(list(ids))
        return EXTRA_RETURNS.reindex(columns=ids)

    model = BarraRiskModel(
        FakeBarra(),
        returns_getter,
        window=10,
        min_factor_obs=1,
        min_specific_obs=1,
    )
    return model, calls


def test_cached_residuals_match_streaming_reference():
    asset_ids = ["A", "B", "C", "D"]  # D has no exposures at all
    model, _ = _model_and_getter()
    var_series, obs_series = model._specific_variance(
        STOCK_RETURNS, FACTOR_RETURNS, asset_ids, pd.Timestamp("2024-02-02")
    )
    ref_var, ref_count = _reference_specific_variance(asset_ids)

    assert obs_series["A"] == ref_count["A"] == 4
    assert obs_series["B"] == ref_count["B"] == 4
    assert obs_series["C"] == ref_count["C"] == 2
    assert obs_series["D"] == ref_count["D"] == 0
    for a in ("A", "B", "C"):
        assert var_series[a] == pytest.approx(ref_var[a], rel=1e-12)
    # D falls back to the cross-sectional median of well-observed assets.
    assert var_series["D"] == pytest.approx(
        np.median([max(ref_var[a], 1e-8) for a in ("A", "B", "C")]), rel=1e-12
    )


def test_specific_variance_layout_independent():
    """#31: value-identical caches must reduce bit-identically.

    ``reindex().to_numpy()`` inherits the block manager's layout, which
    depends on the cache's construction history (concat of monthly frames vs
    a fresh month): the same query can land C-contiguous or F-contiguous.
    ``~np.isnan`` (ufunc, order='K') preserves that order, ``np.where``
    follows it, and ``sum(axis=0)`` associates differently per layout — so
    value-identical residual caches used to yield ULP-level different
    specific variances between the shared-cache and fresh-model paths.

    The two constructions below are value-identical but slice to opposite
    layouts (verified up front); 32x8 / seed 0 demonstrably differs without
    the ``ascontiguousarray`` canonicalization in ``_specific_variance``.
    """
    rng = np.random.default_rng(0)
    n_dates, n_assets = 32, 8
    values = rng.standard_normal((n_dates, n_assets)) * 0.02
    dates = pd.date_range("2024-01-01", periods=n_dates)  # one month
    assets = [f"S{i}" for i in range(n_assets)]

    # F-blocked frame (reindexed slices come back C) vs plain C-blocked frame
    # (reindexed slices come back F as a transposed block view).
    cache_lands_c = pd.DataFrame(
        np.asfortranarray(values.T), index=assets, columns=dates
    ).T
    cache_lands_f = pd.DataFrame(values, index=dates, columns=assets)

    sliced_c = cache_lands_c.reindex(index=dates[:30], columns=assets).to_numpy(dtype=float)
    sliced_f = cache_lands_f.reindex(index=dates[:30], columns=assets).to_numpy(dtype=float)
    assert np.array_equal(sliced_c, sliced_f, equal_nan=True)
    assert sliced_c.flags.c_contiguous and sliced_f.flags.f_contiguous, (
        "test premise stale: pandas layout behaviour changed"
    )

    def variance_from(cache):
        model, _ = _model_and_getter()
        model._residual_cache = cache
        model._computed_months = {(2024, 1)}  # every month cached: no refetch
        returns = pd.DataFrame(0.0, index=dates[:30], columns=assets)  # index-only
        var, obs = model._specific_variance(
            returns, FACTOR_RETURNS, assets, pd.Timestamp("2024-01-31")
        )
        return var, obs

    var_c, obs_c = variance_from(cache_lands_c)
    var_f, obs_f = variance_from(cache_lands_f)
    pd.testing.assert_series_equal(var_c, var_f, check_exact=True)
    pd.testing.assert_series_equal(obs_c, obs_f, check_exact=True)


def test_second_estimate_reuses_cache_without_refetching():
    asset_ids = ["A", "B", "C", "D"]
    model, calls = _model_and_getter()
    first_var, _ = model._specific_variance(
        STOCK_RETURNS, FACTOR_RETURNS, asset_ids, pd.Timestamp("2024-02-02")
    )
    assert calls == [["C"]]  # only the uncovered asset was fetched, once
    assert model._computed_months == {(2024, 1), (2024, 2)}

    # A different universe on a later "rebalance" must be pure cache reads.
    second_var, second_obs = model._specific_variance(
        STOCK_RETURNS, FACTOR_RETURNS, ["B", "A", "D"], pd.Timestamp("2024-02-02")
    )
    assert calls == [["C"]]  # no new fetches
    assert second_obs["A"] == 4 and second_obs["B"] == 4
    assert second_var["A"] == pytest.approx(first_var["A"], rel=0, abs=0)
    assert second_var["B"] == pytest.approx(first_var["B"], rel=0, abs=0)
