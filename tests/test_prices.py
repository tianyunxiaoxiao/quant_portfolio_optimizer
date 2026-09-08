"""PriceLoader wide-panel refactor: behavior parity and pruning tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qpo.data.prices import PriceLoader


def _long_frame() -> pd.DataFrame:
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
    rows = []
    prices = {
        ("A.SZ", 0): [10.0, 11.0, np.nan],
        ("B.SZ", 0): [20.0, 21.0, 22.0],
    }
    for (asset, _), px in prices.items():
        for d, p in zip(dates, px):
            rows.append(
                {
                    "asset_id": asset,
                    "date": d,
                    "adj_close": p,
                    "adj_vwap": p * 1.01,
                    "adj_open": p,
                    "adj_high": p,
                    "adj_low": p,
                    "volume": 1000.0,  # must be ignored / pruned
                    "short_name_latest": "x",  # must be ignored / pruned
                }
            )
    return pd.DataFrame(rows)


def test_get_prices_matches_manual_and_is_float64():
    pl = PriceLoader(_long_frame())
    prices = pl.get_prices(["A.SZ", "B.SZ", "MISSING.SZ"], pd.Timestamp("2024-01-02"))
    assert prices.dtype == np.float64
    assert prices["A.SZ"] == pytest.approx(10.0 * 1.01)
    assert prices["B.SZ"] == pytest.approx(20.0 * 1.01)
    assert np.isnan(prices["MISSING.SZ"])
    assert prices.index.name == "asset_id"


def test_get_price_single_and_missing():
    pl = PriceLoader(_long_frame())
    assert pl.get_price("A.SZ", pd.Timestamp("2024-01-02"), field="adj_close") == pytest.approx(10.0)
    # NaN price and unknown asset both report unavailable
    assert pl.get_price("A.SZ", pd.Timestamp("2024-01-04"), field="adj_close") is None
    assert pl.get_price("ZZ.SZ", pd.Timestamp("2024-01-02")) is None


def test_get_returns_matches_pct_change_semantics():
    pl = PriceLoader(_long_frame())
    ret = pl.get_returns(
        ["A.SZ", "B.SZ"], pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-04")
    )
    # first row is all-NaN and dropped; A: 11/10-1 on 01-03, NaN on 01-04
    assert list(ret.index) == [pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04")]
    assert ret.loc[pd.Timestamp("2024-01-03"), "A.SZ"] == pytest.approx(0.1)
    assert np.isnan(ret.loc[pd.Timestamp("2024-01-04"), "A.SZ"])
    assert ret.loc[pd.Timestamp("2024-01-04"), "B.SZ"] == pytest.approx(22.0 / 21.0 - 1.0)
    assert ret.dtypes.unique() == [np.float64]


def test_from_parquet_prunes_extra_columns(tmp_path):
    df = _long_frame()
    path = tmp_path / "daily_prices_2024.parquet"
    df.to_parquet(path)
    pl = PriceLoader.from_parquet(path)
    assert set(pl._panels) == {"adj_close", "adj_vwap", "adj_open", "adj_high", "adj_low"}
    assert pl.panel("adj_vwap").shape == (3, 2)
    assert pl.panel("adj_vwap").dtypes.unique() == [np.float32]


def test_from_parquet_directory_merges_years(tmp_path):
    df = _long_frame()
    (tmp_path / "daily_prices_2023.parquet").parent.mkdir(exist_ok=True)
    earlier = df.copy()
    earlier["date"] = earlier["date"] - pd.DateOffset(years=1)
    earlier.to_parquet(tmp_path / "daily_prices_2023.parquet")
    df.to_parquet(tmp_path / "daily_prices_2024.parquet")
    pl = PriceLoader.from_parquet(tmp_path)
    assert len(pl.available_dates()) == 6
    assert pl.available_dates().is_monotonic_increasing
    assert pl.get_price("A.SZ", pd.Timestamp("2023-01-02"), field="adj_close") == pytest.approx(10.0)
    assert pl.get_price("A.SZ", pd.Timestamp("2024-01-02"), field="adj_close") == pytest.approx(10.0)


def test_missing_required_columns_raises():
    df = _long_frame().drop(columns=["adj_vwap"])
    with pytest.raises(ValueError, match="missing required columns"):
        PriceLoader(df)
