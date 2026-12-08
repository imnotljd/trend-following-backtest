"""Daily backtest loop with explicit trade timing.

Timeline for one rebalance (default ``exec_delay=1``):

    close of t      month-end; signal and vols computed from data <= t
    close of t+1    trade to the target weights at the closing price
    t+2 onwards     the new positions earn returns

Between rebalances positions drift with prices. Uninvested cash earns the
T-bill rate and borrowed cash (leverage, short proceeds) is netted at the same
rate, so the strategy return is rf + sum_i w_i (r_i - rf).
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from portfolio import daily_returns, trading_cost, vol_target_weights
from signals import make_signal, month_end_dates


@dataclass(frozen=True)
class Config:
    signal: str = "tsmom"          # "tsmom" or "ma"
    lookback_months: int = 12
    ma_fast: int = 50
    ma_slow: int = 200
    excess_signal: bool = True     # TSMOM on returns in excess of cash (MOP 2012)
    vol_method: str = "ewma"
    vol_window: int = 60
    corr_window: int = 252
    target_vol: float = 0.10
    max_leverage: float | None = 3.0
    cost_bps: float = 5.0
    exec_delay: int = 1            # trading days between signal and trade

    def with_(self, **kw) -> "Config":
        return replace(self, **kw)


@dataclass
class BacktestResult:
    returns: pd.Series             # daily net returns
    weights: pd.DataFrame          # end-of-day weights (after any trade)
    trades: pd.DataFrame           # target weights, indexed by execution date
    turnover: pd.Series            # sum |traded| / NAV on each trade date
    costs: pd.Series               # cost / NAV on each trade date
    signals: pd.DataFrame | None = None
    target_weights: pd.DataFrame | None = None  # indexed by signal date

    @property
    def nav(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    def annual_turnover(self) -> float:
        years = len(self.returns) / 252
        return float(self.turnover.sum() / years) if years > 0 else np.nan


def schedule_trades(signal_weights: pd.DataFrame, index: pd.DatetimeIndex,
                    exec_delay: int = 1) -> pd.DataFrame:
    """Move target weights from their signal date to their execution date."""
    if exec_delay < 0:
        raise ValueError("exec_delay must be >= 0")
    pos = index.get_indexer(signal_weights.index)
    if (pos < 0).any():
        raise ValueError("Signal dates must be trading days in the price index")
    exe = pos + exec_delay
    keep = exe < len(index)
    out = signal_weights.loc[keep].copy()
    out.index = index[exe[keep]]
    return out


def simulate(prices: pd.DataFrame, trades: pd.DataFrame, rf: pd.Series | None = None,
             cost_bps: float = 0.0) -> BacktestResult:
    """Mark positions to market each day; rebalance at the close on trade dates.

    ``trades`` holds target weights indexed by the day the trade happens.
    A trade at the close of day d does not earn day d's return.
    """
    index = prices.index
    trades = trades.reindex(columns=prices.columns).fillna(0.0)
    trades = trades.loc[trades.index.isin(index)]
    if trades.empty:
        raise ValueError("No trades inside the price history")

    R = daily_returns(prices).fillna(0.0).to_numpy()
    rf_d = (rf.reindex(index).fillna(0.0) if rf is not None
            else pd.Series(0.0, index=index)).to_numpy()
    tradeable = prices.notna().to_numpy()
    plan = {index.get_loc(d): row.to_numpy() for d, row in trades.iterrows()}

    i0 = min(plan)
    n = len(prices.columns)
    h = np.zeros(n)                 # dollar holdings
    cash = 1.0
    navs, wts = [], []
    turn, cost = {}, {}

    for i in range(i0, len(index)):
        if i > i0:
            h = h * (1 + R[i])
            cash *= 1 + rf_d[i]
        V = h.sum() + cash
        if i in plan:
            w = np.where(tradeable[i], plan[i], 0.0)
            target = w * V
            traded = (target - h) / V          # trade as a fraction of NAV
            c = trading_cost(traded, cost_bps) * V
            turn[index[i]] = np.abs(traded).sum()
            cost[index[i]] = c / V
            h, cash = target, V - target.sum() - c
            V -= c
        navs.append(V)
        wts.append(h / V)

    dates = index[i0:]
    nav = pd.Series(navs, index=dates)
    rets = nav.pct_change()
    rets.iloc[0] = nav.iloc[0] - 1.0
    return BacktestResult(
        returns=rets.rename("return"),
        weights=pd.DataFrame(wts, index=dates, columns=prices.columns),
        trades=trades,
        turnover=pd.Series(turn, name="turnover"),
        costs=pd.Series(cost, name="cost"),
    )


# --------------------------------------------------------------------------- #
# Strategy
# --------------------------------------------------------------------------- #
def strategy_targets(prices: pd.DataFrame, rf: pd.Series | None,
                     cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(signals, target weights), both indexed by month-end signal date."""
    sig = make_signal(prices, cfg.signal, lookback_months=cfg.lookback_months,
                      ma_fast=cfg.ma_fast, ma_slow=cfg.ma_slow,
                      rf=rf if cfg.excess_signal else None)
    tw = vol_target_weights(sig, prices, vol_method=cfg.vol_method,
                            vol_window=cfg.vol_window, corr_window=cfg.corr_window,
                            target_vol=cfg.target_vol, max_leverage=cfg.max_leverage)
    live = (tw != 0).any(axis=1)
    if not live.any():
        raise ValueError("No positions: not enough history for signals and vols")
    first = live.idxmax()
    return sig.loc[first:], tw.loc[first:]


def run_strategy(prices: pd.DataFrame, rf: pd.Series | None = None,
                 cfg: Config = Config()) -> BacktestResult:
    sig, tw = strategy_targets(prices, rf, cfg)
    res = simulate(prices, schedule_trades(tw, prices.index, cfg.exec_delay), rf, cfg.cost_bps)
    res.signals, res.target_weights = sig, tw
    return res


# --------------------------------------------------------------------------- #
# Benchmarks
# --------------------------------------------------------------------------- #
def buy_and_hold(prices: pd.DataFrame, start, rf: pd.Series | None = None,
                 weights: dict[str, float] | None = None,
                 cost_bps: float = 0.0) -> BacktestResult:
    """Buy once at the close of ``start`` (equal weight by default), never rebalance."""
    start = prices.index[prices.index.get_indexer([pd.Timestamp(start)], method="bfill")[0]]
    if weights is None:
        live = prices.loc[start].dropna().index
        weights = {t: 1 / len(live) for t in live}
    trades = pd.DataFrame([weights], index=[start])
    return simulate(prices, trades, rf, cost_bps)


def fixed_mix(prices: pd.DataFrame, weights: dict[str, float], start,
              rf: pd.Series | None = None, cost_bps: float = 0.0) -> BacktestResult:
    """Constant weights, rebalanced at each month-end close (e.g. 60/40)."""
    start = prices.index[prices.index.get_indexer([pd.Timestamp(start)], method="bfill")[0]]
    dates = month_end_dates(prices.index)
    dates = pd.DatetimeIndex([start]).append(dates[dates > start])
    trades = pd.DataFrame([weights] * len(dates), index=dates)
    return simulate(prices, trades, rf, cost_bps)
