"""Regression tests for the qbt-compatible factor value import contract.

The upstream qbt system (and the composite synthesis system that exports the
same wide-table format) may deliver parquet files whose index is unsorted or
carries a time component, whose column names carry whitespace, or whose
payload columns are object dtype. All of these must either be normalized on
import (sorting, day-normalization, stripping) or fail loudly (non-numeric
columns, duplicates) — never pass through broken or silently degrade.
"""

import numpy as np
import pandas as pd
import pytest

from qpo.data.factor_values import inspect_factor_values, load_factor_values


def make_frame(**kwargs):
    data = pd.DataFrame(
        {"A": [3.0, 2.0, 1.0], "B": [1.0, 2.0, 3.0]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )
    data.attrs.update(kwargs)
    return data


def test_unsorted_index_is_sorted_instead_of_rejected():
    raw = make_frame().iloc[::-1]
    inspected = inspect_factor_values(raw)
    normalized = inspected["normalized_frame"]
    assert list(normalized.index) == list(pd.to_datetime(
        ["2024-01-02", "2024-01-03", "2024-01-04"]
    ))
    assert inspected["n_dates"] == 3


def test_index_with_time_component_is_normalized_to_day():
    idx = pd.to_datetime(
        ["2024-01-02 15:00:00", "2024-01-03 09:31:00", "2024-01-04 00:00:00"]
    )
    raw = make_frame()
    raw.index = idx
    inspected = inspect_factor_values(raw)
    normalized = inspected["normalized_frame"]
    assert all(ts == ts.normalize() for ts in normalized.index)
    # Downstream trade-date lookups must now succeed.
    assert pd.Timestamp("2024-01-02") in normalized.index


def test_same_day_different_times_is_rejected_as_duplicate():
    idx = pd.to_datetime(["2024-01-02 15:00:00", "2024-01-02 09:31:00"])
    raw = pd.DataFrame(
        {"A": [3.0, 2.0], "B": [1.0, 2.0]}, index=idx
    )
    with pytest.raises(ValueError, match="duplicate dates"):
        inspect_factor_values(raw)


def test_column_names_are_stripped():
    raw = make_frame()
    raw.columns = ["  A ", "B"]
    inspected = inspect_factor_values(raw)
    assert list(inspected["normalized_frame"].columns) == ["A", "B"]


def test_whitespace_column_collision_is_rejected():
    raw = make_frame()
    raw.columns = ["A", " A"]
    with pytest.raises(ValueError, match="duplicate asset_ids"):
        inspect_factor_values(raw)


def test_object_column_with_numeric_values_is_accepted():
    raw = make_frame()
    raw["C"] = pd.Series(["1.5", "2.5", "3.5"], index=raw.index, dtype=object)
    inspected = inspect_factor_values(raw)
    normalized = inspected["normalized_frame"]
    assert normalized["C"].tolist() == [1.5, 2.5, 3.5]


def test_non_numeric_column_is_rejected_loudly():
    raw = make_frame()
    raw["BAD"] = pd.Series(["x", "y", "z"], index=raw.index, dtype=object)
    with pytest.raises(ValueError, match="cannot be converted to numeric.*BAD"):
        inspect_factor_values(raw)


def test_duplicate_columns_are_rejected():
    raw = make_frame()
    raw.columns = ["A", "A"]
    with pytest.raises(ValueError, match="duplicate asset_ids"):
        inspect_factor_values(raw)


def test_inf_values_become_nan():
    raw = make_frame()
    raw.iloc[0, 0] = np.inf
    inspected = inspect_factor_values(raw)
    assert np.isnan(inspected["normalized_frame"].iloc[0, 0])


def test_round_trip_through_parquet_preserves_scores(tmp_path):
    raw = make_frame()
    raw.index = pd.to_datetime(
        ["2024-01-02 15:00:00", "2024-01-03 09:31:00", "2024-01-04 10:00:00"]
    )
    raw = raw.iloc[::-1]  # unsorted + timestamped
    path = tmp_path / "factor.parquet"
    raw.to_parquet(path)

    fv = load_factor_values(path, direction=-1)
    scores = fv.get_scores(pd.Timestamp("2024-01-02"))
    assert scores["A"] == pytest.approx(-3.0)
    assert fv.stats.n_dates == 3
