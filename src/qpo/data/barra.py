"""Barra v2 risk-model data loading (RQData export).

Expected on-disk layout (produced by ``download_rqdata_barra_v2.py``)::

    root/
      manifest.json
      barra_v2_factor_returns_YYYY_YYYY.parquet   (date + 48 factor columns)
      exposures/year=YYYY/month=MM/barra_v2_exposure.parquet
          columns: date, order_book_id, <48 factor columns>

Asset identifiers are converted from RQData style (``000001.XSHE``) to the
Wind style used by the rest of the system (``000001.SZ``).
"""

from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path

import pandas as pd

_EXCHANGE_MAP = {"XSHE": ".SZ", "XSHG": ".SH", "XBEI": ".BJ"}
_EXCHANGE_MAP_INV = {v.lstrip("."): k for k, v in _EXCHANGE_MAP.items()}

#: The 17 Barra v2 style factors; every other factor column is an industry dummy.
STYLE_FACTORS = frozenset(
    {
        "beta",
        "book_to_price",
        "comovement",
        "dividend_yield",
        "earnings_quality",
        "earnings_variability",
        "earnings_yield",
        "growth",
        "investment_quality",
        "leverage",
        "liquidity",
        "longterm_reversal",
        "mid_cap",
        "momentum",
        "profitability",
        "residual_volatility",
        "size",
    }
)


def rq_to_wind(order_book_id: str) -> str:
    """Convert an RQData id (``000001.XSHE``) to Wind style (``000001.SZ``)."""
    code, _, suffix = order_book_id.partition(".")
    if suffix not in _EXCHANGE_MAP:
        raise ValueError(f"Unknown RQData exchange suffix in {order_book_id!r}")
    return code + _EXCHANGE_MAP[suffix]


def wind_to_rq(asset_id: str) -> str:
    """Convert a Wind id (``000001.SZ``) to RQData style (``000001.XSHE``)."""
    code, _, suffix = asset_id.partition(".")
    if suffix not in _EXCHANGE_MAP_INV:
        raise ValueError(f"Unknown Wind exchange suffix in {asset_id!r}")
    return code + "." + _EXCHANGE_MAP_INV[suffix]


class BarraLoader:
    """Point-in-time access to Barra v2 exposures and factor returns.

    Exposures are stored in monthly parquet partitions.  Partitions are loaded
    lazily and kept in a small LRU cache (``cache_months``), because a single
    risk-estimation window (~240 trading days) spans roughly a year of
    partitions and consecutive rebalances reuse most of them.
    """

    EXPOSURE_FILE = "barra_v2_exposure.parquet"

    def __init__(
        self,
        root: str | Path,
        factor_returns: pd.DataFrame,
        factor_columns: list[str],
        cache_months: int = 14,
    ):
        self.root = Path(root)
        self._factor_returns = factor_returns
        self.factor_columns = list(factor_columns)
        self._cache: OrderedDict[tuple[int, int], pd.DataFrame] = OrderedDict()
        self._cache_months = max(1, int(cache_months))
        self._months_on_disk = self._scan_months()

    # ------------------------------------------------------------------ setup

    @classmethod
    def from_directory(
        cls,
        root: str | Path,
        factor_returns_file: str = "barra_v2_factor_returns_2019_2026.parquet",
        cache_months: int = 14,
    ) -> "BarraLoader":
        root = Path(root)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Barra manifest not found: {manifest_path}")
        with open(manifest_path, encoding="utf-8") as fh:
            manifest = json.load(fh)

        exposures_dir = root / "exposures"
        if not exposures_dir.is_dir():
            raise FileNotFoundError(f"Barra exposures directory not found: {exposures_dir}")

        fr_path = root / factor_returns_file
        if not fr_path.exists():
            raise FileNotFoundError(f"Barra factor returns not found: {fr_path}")
        fr = pd.read_parquet(fr_path)
        if "date" not in fr.columns:
            raise ValueError("Barra factor returns must contain a 'date' column")
        fr["date"] = pd.to_datetime(fr["date"])
        fr = fr.set_index("date").sort_index()
        if fr.index.has_duplicates:
            raise ValueError("Barra factor returns contain duplicate dates")

        factor_columns = list(manifest.get("exposure_factor_columns", []))
        if not factor_columns:
            raise ValueError("Barra manifest has no exposure_factor_columns")
        missing = [c for c in factor_columns if c not in fr.columns]
        if missing:
            raise ValueError(f"Factor returns missing manifest factors: {missing[:5]}")

        return cls(root, fr, factor_columns, cache_months=cache_months)

    def _scan_months(self) -> list[tuple[int, int]]:
        months: list[tuple[int, int]] = []
        exposures_dir = self.root / "exposures"
        for year_dir in sorted(exposures_dir.glob("year=*")):
            try:
                year = int(year_dir.name.split("=", 1)[1])
            except ValueError:
                continue
            for month_dir in sorted(year_dir.glob("month=*")):
                try:
                    month = int(month_dir.name.split("=", 1)[1])
                except ValueError:
                    continue
                months.append((year, month))
        if not months:
            raise FileNotFoundError(f"No exposures/year=*/month=* partitions under {exposures_dir}")
        return sorted(months)

    # ------------------------------------------------------- factor returns

    @property
    def factor_returns(self) -> pd.DataFrame:
        """Daily factor returns indexed by date."""
        return self._factor_returns

    def get_factor_returns(
        self,
        end_date: pd.Timestamp,
        window: int,
    ) -> pd.DataFrame:
        """Return up to ``window`` factor-return rows dated <= end_date."""
        end_date = pd.Timestamp(end_date).normalize()
        sub = self._factor_returns.loc[self._factor_returns.index <= end_date]
        return sub.tail(window)

    # ------------------------------------------------------------ exposures

    def _load_month(self, year: int, month: int) -> pd.DataFrame:
        key = (year, month)
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            return cached
        path = self.root / "exposures" / f"year={year}" / f"month={month:02d}" / self.EXPOSURE_FILE
        if not path.exists():
            raise FileNotFoundError(f"Barra exposure partition not found: {path}")
        df = pd.read_parquet(path, columns=["date", "order_book_id", *self.factor_columns])
        df["date"] = pd.to_datetime(df["date"])
        df["asset_id"] = df["order_book_id"].map(rq_to_wind)
        df = df.drop(columns=["order_book_id"])
        # float32 halves the cache footprint; exposures are O(1) standardized values.
        factor_cols = [c for c in df.columns if c not in ("date", "asset_id")]
        df[factor_cols] = df[factor_cols].astype("float32")
        df = df.sort_values(["date", "asset_id"], kind="stable").reset_index(drop=True)
        self._cache[key] = df
        if len(self._cache) > self._cache_months:
            self._cache.popitem(last=False)
        return df

    def _snapshot_date(self, date: pd.Timestamp) -> pd.Timestamp | None:
        """Latest exposure date on disk that is <= ``date``."""
        date = pd.Timestamp(date).normalize()
        # Walk back month by month (at most 24 partitions) to find a usable date.
        year, month = date.year, date.month
        for _ in range(24):
            if (year, month) in self._months_on_disk:
                df = self._load_month(year, month)
                sub = df.loc[df["date"] <= date, "date"]
                if not sub.empty:
                    return pd.Timestamp(sub.max())
            year, month = (year - 1, 12) if month == 1 else (year, month - 1)
        return None

    def snapshot_date(self, date: pd.Timestamp, lag: int = 0) -> pd.Timestamp | None:
        """Exposure snapshot date that ``get_exposures`` would use for ``date``."""
        effective = pd.Timestamp(date).normalize()
        if lag:
            # Shift backwards over factor-return dates, which mirror trading days.
            fr_index = self._factor_returns.index
            pos = fr_index.searchsorted(effective, side="right")
            effective = fr_index[max(0, pos - 1 - lag)]
        return self._snapshot_date(effective)

    def get_exposures(
        self,
        date: pd.Timestamp,
        asset_ids: list[str] | None = None,
        lag: int = 0,
    ) -> pd.DataFrame:
        """Return the point-in-time exposure snapshot: index=asset_id, columns=factors.

        The snapshot is the latest exposure date <= ``date - lag``.  Assets in
        ``asset_ids`` without a Barra exposure are dropped from the result.
        """
        snap = self.snapshot_date(date, lag=lag)
        if snap is None:
            raise ValueError(f"No Barra exposures available on or before {pd.Timestamp(date).date()}")
        df = self._load_month(snap.year, snap.month)
        day = df.loc[df["date"] == snap].drop(columns=["date"]).set_index("asset_id")
        day = day.astype("float64")
        if asset_ids is not None:
            day = day.reindex(index=asset_ids).dropna(how="all")
        return day.sort_index()

    def iter_exposure_panels(
        self,
        dates: pd.DatetimeIndex,
        asset_ids: list[str],
    ):
        """Yield ``(date, X_df)`` exposure panels for the requested dates.

        ``X_df`` is indexed by ``asset_id`` (reindexed; missing assets produce
        NaN rows) with the 48 factor columns.  Used for streaming residual
        computation without materializing the whole window at once.
        """
        asset_index = pd.Index(asset_ids)
        wanted = pd.DatetimeIndex(pd.to_datetime(sorted(set(dates)))).normalize()
        for date in wanted:
            df = self._load_month(date.year, date.month)
            day = df.loc[df["date"] == date].drop(columns=["date"]).set_index("asset_id")
            day = day.astype("float64").reindex(index=asset_index)
            yield date, day

    # ----------------------------------------------------------- properties

    @property
    def style_factors(self) -> list[str]:
        return [c for c in self.factor_columns if c in STYLE_FACTORS]

    @property
    def industry_factors(self) -> list[str]:
        return [c for c in self.factor_columns if c not in STYLE_FACTORS]

    @property
    def first_exposure_date(self) -> pd.Timestamp:
        year, month = self._months_on_disk[0]
        return pd.Timestamp(self._load_month(year, month)["date"].min())

    @property
    def last_exposure_date(self) -> pd.Timestamp:
        year, month = self._months_on_disk[-1]
        return pd.Timestamp(self._load_month(year, month)["date"].max())

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"BarraLoader(root={self.root.name}, factors={len(self.factor_columns)}, "
            f"months={len(self._months_on_disk)}, "
            f"factor_returns={len(self._factor_returns)}d)"
        )
