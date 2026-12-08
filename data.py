"""Download and clean daily total-return ETF prices (plus a T-bill rate).

Prices are yfinance closes with ``auto_adjust=True``: split- and dividend-
adjusted, so day-on-day changes are total returns. ETF expense ratios are
already netted out of the price, because they accrue daily inside the fund NAV.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

UNIVERSE: dict[str, str] = {
    "SPY": "Equity", "EFA": "Equity", "EEM": "Equity",
    "TLT": "Bond", "IEF": "Bond",
    "GLD": "Commodity", "DBC": "Commodity",
    "UUP": "FX", "FXE": "FX", "FXY": "FX",
}
TICKERS: list[str] = list(UNIVERSE)
RF_TICKER = "^IRX"  # 13-week T-bill, quoted in % per year
DEFAULT_START = "2007-01-01"
TRADING_DAYS = 252
CACHE_DIR = Path(__file__).resolve().parent / "data"


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def _close_from_yf(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Pull the 'Close' field out of a yfinance frame, whatever its layout."""
    if isinstance(raw.columns, pd.MultiIndex):
        for level in range(raw.columns.nlevels):
            if "Close" in raw.columns.get_level_values(level):
                return raw.xs("Close", axis=1, level=level)
        raise KeyError("No 'Close' field in yfinance output")
    return raw[["Close"]].rename(columns={"Close": tickers[0]})


def download_prices(tickers: list[str] = TICKERS, start: str = DEFAULT_START,
                    end: str | None = None) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data (network or ticker problem)")
    px = _close_from_yf(raw, tickers)
    missing = [t for t in tickers if t not in px.columns]
    if missing:
        raise RuntimeError(f"Missing tickers from download: {missing}")
    return px[tickers]


def download_rf(start: str = DEFAULT_START, end: str | None = None) -> pd.Series:
    """Daily risk-free rate (simple, per trading day) from the 13-week T-bill yield."""
    import yfinance as yf

    raw = yf.download(RF_TICKER, start=start, end=end, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError("Could not download ^IRX")
    y = _close_from_yf(raw, [RF_TICKER]).iloc[:, 0]
    return (y / 100.0 / TRADING_DAYS).rename("rf")


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def clean_prices(px: pd.DataFrame, max_ffill: int = 5,
                 jump_threshold: float = 0.25) -> pd.DataFrame:
    """Sort, de-duplicate, drop bad values, fill short gaps, flag odd jumps.

    * Non-positive prices are treated as missing.
    * Gaps of up to ``max_ffill`` days are forward-filled (a zero return on the
      missing day). Nothing is filled *before* an ETF's first price, so assets
      enter the panel at inception rather than with fabricated history.
    * Daily moves larger than ``jump_threshold`` are reported, not altered.
    """
    px = px.copy()
    px.index = pd.to_datetime(px.index)
    if px.index.tz is not None:
        px.index = px.index.tz_localize(None)
    px = px.sort_index()
    px = px[~px.index.duplicated(keep="last")]
    px = px.where(px > 0)
    px = px.dropna(how="all")
    px = px.ffill(limit=max_ffill)

    rets = px / px.shift(1) - 1
    jumps = rets.abs() > jump_threshold
    if jumps.to_numpy().any():
        where = [(d.date(), c) for d, c in jumps.stack()[lambda s: s].index]
        warnings.warn(f"Daily moves > {jump_threshold:.0%}: {where[:10]}", stacklevel=2)
    return px


def align_rf(rf: pd.Series | None, index: pd.DatetimeIndex) -> pd.Series:
    """Put the daily rate on the ETF calendar (forward-fill T-bill holidays)."""
    if rf is None:
        return pd.Series(0.0, index=index, name="rf")
    rf = rf.copy()
    rf.index = pd.to_datetime(rf.index)
    if rf.index.tz is not None:
        rf.index = rf.index.tz_localize(None)
    return rf.reindex(rf.index.union(index)).ffill().reindex(index).fillna(0.0).rename("rf")


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def load_data(start: str = DEFAULT_START, end: str | None = None,
              refresh: bool = False, cache_dir: Path = CACHE_DIR
              ) -> tuple[pd.DataFrame, pd.Series]:
    """Return (prices, rf). Uses a CSV cache so results are reproducible offline."""
    cache_dir = Path(cache_dir)
    p_file, r_file = cache_dir / "prices.csv", cache_dir / "rf.csv"

    if refresh or not p_file.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        download_prices(start=start, end=end).to_csv(p_file)
        try:
            download_rf(start=start, end=end).to_csv(r_file)
        except Exception as exc:  # the backtest still runs with rf = 0
            warnings.warn(f"T-bill download failed, using rf = 0: {exc}", stacklevel=2)
            if r_file.exists():
                r_file.unlink()

    px = clean_prices(pd.read_csv(p_file, index_col=0, parse_dates=True))
    px = px.loc[start:end] if end else px.loc[start:]
    rf = (pd.read_csv(r_file, index_col=0, parse_dates=True).iloc[:, 0]
          if r_file.exists() else None)
    return px, align_rf(rf, px.index)


# --------------------------------------------------------------------------- #
# Synthetic data (tests and offline demo only)
# --------------------------------------------------------------------------- #
def synthetic_prices(start: str = "2007-01-01", end: str = "2025-12-31",
                     tickers: list[str] = TICKERS, seed: int = 0,
                     late_listings: dict[str, str] | None = None) -> pd.DataFrame:
    """Random prices with persistent trends, for testing the pipeline offline.

    Each asset's drift flips sign on average once a year, so a trend rule has
    something to find. ``late_listings`` blanks prices before a given date to
    mimic ETFs that launched after ``start`` (UUP and FXY did, in Feb 2007).
    """
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, end)
    n, k = len(idx), len(tickers)
    vols = rng.uniform(0.05, 0.25, k)

    state = rng.choice([-1.0, 1.0], k)
    drift = np.empty((n, k))
    for i in range(n):
        state = np.where(rng.random(k) < 1 / 250, -state, state)
        drift[i] = state
    common = rng.standard_normal((n, 1))
    z = 0.3 * common + np.sqrt(1 - 0.09) * rng.standard_normal((n, k))
    r = drift * 0.5 * vols / TRADING_DAYS + z * vols / np.sqrt(TRADING_DAYS)
    px = pd.DataFrame(100 * np.exp(np.cumsum(np.log1p(r), axis=0)), index=idx, columns=tickers)

    if late_listings is None:
        late_listings = {t: "2007-02-20" for t in ("UUP", "FXY") if t in tickers}
    for t, d in late_listings.items():
        px.loc[px.index < pd.Timestamp(d), t] = np.nan
    return px


def synthetic_rf(index: pd.DatetimeIndex, annual_rate: float = 0.02) -> pd.Series:
    return pd.Series(annual_rate / TRADING_DAYS, index=index, name="rf")
