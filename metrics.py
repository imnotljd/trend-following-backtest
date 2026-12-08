"""Performance metrics on daily simple returns."""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def cagr(r: pd.Series) -> float:
    r = r.dropna()
    if r.empty:
        return np.nan
    growth = float((1 + r).prod())
    return growth ** (TRADING_DAYS / len(r)) - 1 if growth > 0 else -1.0


def ann_vol(r: pd.Series) -> float:
    return float(r.dropna().std(ddof=1) * np.sqrt(TRADING_DAYS))


def sharpe(r: pd.Series, rf: pd.Series | None = None) -> float:
    """Annualised Sharpe ratio of returns in excess of ``rf`` (daily rates)."""
    ex = r if rf is None else r - rf.reindex(r.index).fillna(0.0)
    ex = ex.dropna()
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else np.nan


def drawdown(r: pd.Series) -> pd.Series:
    nav = (1 + r.fillna(0.0)).cumprod()
    peak = np.maximum(nav.cummax(), 1.0)   # starting capital counts as a peak
    return nav / peak - 1


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown(r).min())


def calmar(r: pd.Series) -> float:
    mdd = max_drawdown(r)
    return cagr(r) / abs(mdd) if mdd < 0 else np.nan


def summary(r: pd.Series, rf: pd.Series | None = None) -> pd.Series:
    return pd.Series({
        "CAGR": cagr(r),
        "Vol": ann_vol(r),
        "Sharpe": sharpe(r, rf),
        "MaxDD": max_drawdown(r),
        "Calmar": calmar(r),
    })


def perf_table(returns: dict[str, pd.Series], rf: pd.Series | None = None) -> pd.DataFrame:
    return pd.DataFrame({k: summary(v, rf) for k, v in returns.items()}).T


def compound(r: pd.Series, freq: str = "M") -> pd.Series:
    """Compound daily returns into calendar periods ('M', 'Q' or 'Y')."""
    r = r.dropna()
    out = (1 + r).groupby(r.index.to_period(freq)).prod() - 1
    out.index = out.index.to_timestamp(how="end").normalize()
    return out


def calendar_returns(r: pd.Series) -> pd.Series:
    out = compound(r, "Y")
    out.index = out.index.year
    return out


def year_table(returns: dict[str, pd.Series], years: list[int]) -> pd.DataFrame:
    """Calendar-year returns; a year whose data starts mid-year says so in its label."""
    rows = {}
    for y in years:
        vals, first = {}, None
        for name, r in returns.items():
            inside = r[r.index.year == y].dropna()
            vals[name] = float((1 + inside).prod() - 1) if len(inside) else np.nan
            if len(inside):
                first = inside.index[0] if first is None else min(first, inside.index[0])
        partial = first is not None and first > pd.Timestamp(f"{y}-01-10")
        rows[f"{y} (from {first:%d %b})" if partial else str(y)] = vals
    return pd.DataFrame(rows).T


def correlation(a: pd.Series, b: pd.Series, freq: str = "D") -> float:
    if freq != "D":
        a, b = compound(a, freq), compound(b, freq)
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    return float(both.iloc[:, 0].corr(both.iloc[:, 1]))
