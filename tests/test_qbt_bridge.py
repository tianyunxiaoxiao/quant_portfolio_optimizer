"""qpo → qbt bridge: weight_records conversion and contract validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qpo.bridge.qbt_bridge import (
    export_target_weights,
    run_qbt_backtest,
    weight_records_to_target_frame,
)


def _records() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(["2024-01-31", "2024-02-29"]),
            "trade_date": pd.to_datetime(["2024-02-01", "2024-03-01"]),
            "A.SZ": [0.5, 0.4],
            "B.SH": [0.3, np.nan],  # NaN -> 0 (qbt nan_is_zero_target)
            "C.SZ": [0.2, 0.1],
        }
    )


def test_conversion_shape_index_and_nan_semantics():
    frame = weight_records_to_target_frame(_records())
    assert list(frame.index) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    assert list(frame.columns) == ["A.SZ", "B.SH", "C.SZ"]
    assert frame.index.name == "date"
    assert frame.loc[pd.Timestamp("2024-02-29"), "B.SH"] == 0.0
    assert frame.sum(axis=1).tolist() == pytest.approx([1.0, 0.5])
    assert frame.dtypes.map(lambda d: d == np.float64).all()


def test_conversion_rejects_negative_and_overflow_and_duplicates():
    bad = _records()
    bad.loc[0, "A.SZ"] = -0.1
    with pytest.raises(ValueError, match="non-negative"):
        weight_records_to_target_frame(bad)

    over = _records()
    over.loc[0, "A.SZ"] = 0.9  # row sum 1.4 > 1
    with pytest.raises(ValueError, match="超过|> 1"):
        weight_records_to_target_frame(over)

    dup = pd.concat([_records(), _records().head(1)])
    with pytest.raises(ValueError, match="duplicate"):
        weight_records_to_target_frame(dup)

    with pytest.raises(ValueError, match="rebalance_date"):
        weight_records_to_target_frame(pd.DataFrame({"A.SZ": [0.5]}))

    with pytest.raises(ValueError, match="empty"):
        weight_records_to_target_frame(pd.DataFrame())


def test_solver_tolerance_overflow_is_renormalized_not_rejected():
    recs = _records()
    # CVXPY-style epsilon: row sum 1 + 1e-9 must be scaled back to exactly 1.
    recs.loc[0, "A.SZ"] = 0.5 + 1e-9
    frame = weight_records_to_target_frame(recs)
    assert frame.loc[frame.index[0]].sum() == pytest.approx(1.0, abs=0.0)
    # Beyond the 1e-6 tolerance it is a real contract violation.
    recs.loc[0, "A.SZ"] = 0.51
    with pytest.raises(ValueError, match="> 1"):
        weight_records_to_target_frame(recs)


def test_export_roundtrip(tmp_path):
    path = export_target_weights(_records(), tmp_path / "targets.parquet")
    loaded = pd.read_parquet(path)
    frame = weight_records_to_target_frame(_records())
    pd.testing.assert_frame_equal(loaded, frame)


def test_month_end_schedule_carries_no_inferred_freq(tmp_path):
    """#32: three month-end signal dates make DatetimeIndex infer freq='BM'.
    The bridge must hand over (and persist) an index without that accidental
    attribute — parquet drops it, so the in-memory frame must not carry it
    either, or the two hand-off paths diverge."""
    recs = pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(
                ["2024-01-31", "2024-02-29", "2024-03-29"]
            ),
            "trade_date": pd.to_datetime(
                ["2024-02-01", "2024-03-01", "2024-04-01"]
            ),
            "A.SZ": [0.5, 0.4, 0.6],
            "B.SH": [0.3, 0.3, 0.2],
            "C.SZ": [0.2, 0.3, 0.2],
        }
    )
    # premise: the bridge's construction route (DatetimeIndex + .normalize())
    # is what triggers pandas' freq inference here — normalize re-computes it.
    assert (
        pd.DatetimeIndex(pd.to_datetime(recs["rebalance_date"])).normalize().freq
        is not None
    )

    frame = weight_records_to_target_frame(recs)
    assert frame.index.freq is None, "bridge frame must not carry an inferred freq"

    loaded = pd.read_parquet(export_target_weights(recs, tmp_path / "t.parquet"))
    pd.testing.assert_frame_equal(loaded, frame, check_exact=True)


def test_run_qbt_backtest_requires_explicit_qbt_root(monkeypatch):
    """The published library carries no machine-specific default paths: without
    QPO_QBT_ROOT / QPO_WAREHOUSE (or explicit arguments) the runner must fail
    with instructions instead of silently importing from a developer's disk."""
    monkeypatch.delenv("QPO_QBT_ROOT", raising=False)
    monkeypatch.delenv("QPO_WAREHOUSE", raising=False)
    frame = pd.DataFrame({"A.SZ": [0.5, 0.4]}, index=pd.to_datetime(["2024-01-31", "2024-02-29"]))

    with pytest.raises(ValueError, match="QPO_QBT_ROOT"):
        run_qbt_backtest(frame)

    with pytest.raises(ValueError, match="QPO_WAREHOUSE"):
        run_qbt_backtest(frame, qbt_root="/nonexistent-qbt-root")
