"""Trend signals, evaluated on the last trading day of each month.

Every signal at date t is built only from prices up to and including t.
Values are +1 (long), -1 (short), 0 (flat) or NaN (not enough history yet).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last trading day of each calendar month in ``index``.

    This uses the trading calendar (known in advance), not price data.
    """
    s = pd.Series(index, index=index)
    return pd.DatetimeIndex(s.groupby(index.to_period("M")).last().to_numpy())


def excess_return_index(prices: pd.DataFrame, rf: pd.Series | None = None) -> pd.DataFrame:
    """Cumulative (excess) total-return index; NaN before each asset lists."""
    r = prices / prices.shift(1) - 1
    if rf is not None:
        r = r.sub(rf.reindex(r.index).fillna(0.0), axis=0)
    idx = (1 + r.fillna(0.0)).cumprod()
    return idx.where(prices.notna())


def tsmom_signal(prices: pd.DataFrame, lookback_months: int = 12,
                 rf: pd.Series | None = None) -> pd.DataFrame:
    """Time-series momentum (Moskowitz, Ooi & Pedersen 2012).

    Sign of the trailing ``lookback_months`` return, measured month-end to
    month-end. If ``rf`` is given the return is in excess of cash, as in the
    paper; otherwise it is the plain total return.
    """
    idx = excess_return_index(prices, rf)
    monthly = idx.loc[month_end_dates(prices.index)]
    past = monthly / monthly.shift(lookback_months) - 1
    return np.sign(past)


def ma_crossover_signal(prices: pd.DataFrame, fast: int = 50, slow: int = 200) -> pd.DataFrame:
    """Long if the fast moving average is above the slow one, else short."""
    f = prices.rolling(fast, min_periods=fast).mean()
    s = prices.rolling(slow, min_periods=slow).mean()
    return np.sign(f - s).loc[month_end_dates(prices.index)]


def make_signal(prices: pd.DataFrame, kind: str = "tsmom", *, lookback_months: int = 12,
                ma_fast: int = 50, ma_slow: int = 200,
                rf: pd.Series | None = None) -> pd.DataFrame:
    if kind == "tsmom":
        return tsmom_signal(prices, lookback_months, rf)
    if kind == "ma":
        return ma_crossover_signal(prices, ma_fast, ma_slow)
    raise ValueError(f"Unknown signal kind: {kind!r}")
