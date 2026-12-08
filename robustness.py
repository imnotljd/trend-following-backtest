"""Robustness checks: lookback, trading costs, in-sample / out-of-sample.

Protocol for the split: the lookback is chosen by in-sample Sharpe only
(2007-2018). The chosen setting is then evaluated once on 2019 onwards. The
strategy has no other fitted state, so the out-of-sample slice of a full run
is exactly what a fresh run started in 2019 with the frozen setting would
produce: positions held in Jan 2019 come from Dec 2018 data.
"""
from __future__ import annotations

import pandas as pd

from backtest import Config, run_strategy, schedule_trades, simulate, strategy_targets
from metrics import cagr, max_drawdown, sharpe, summary

IS_END = "2018-12-31"
OOS_START = "2019-01-01"


def run_lookbacks(prices, rf, cfg: Config, lookbacks=(1, 3, 6, 12)) -> dict:
    return {L: run_strategy(prices, rf, cfg.with_(lookback_months=L)) for L in lookbacks}


def common_start(runs) -> pd.Timestamp:
    """First date on which every run has returns, so comparisons are like for like."""
    return max(r.returns.index[0] for r in runs.values())


def lookback_sensitivity(runs: dict, rf, start=None, is_end=IS_END,
                         oos_start=OOS_START) -> pd.DataFrame:
    start = start or common_start(runs)
    rows = {}
    for L, r in runs.items():
        x = r.returns.loc[start:]
        rows[L] = {"Full": sharpe(x, rf),
                   "In-sample": sharpe(x.loc[:is_end], rf),
                   "Out-of-sample": sharpe(x.loc[oos_start:], rf)}
    out = pd.DataFrame(rows).T
    out.index.name = "Lookback (months)"
    return out


def cost_sensitivity(prices, rf, cfg: Config, costs=(0, 5, 10, 20), start=None) -> pd.DataFrame:
    """Same positions, different cost per side. Weights do not depend on cost."""
    _, tw = strategy_targets(prices, rf, cfg)
    trades = schedule_trades(tw, prices.index, cfg.exec_delay)
    rows = {}
    for c in costs:
        res = simulate(prices, trades, rf, c)
        x = res.returns.loc[start:] if start else res.returns
        years = len(x) / 252
        rows[c] = {"CAGR": cagr(x), "Sharpe": sharpe(x, rf), "MaxDD": max_drawdown(x),
                   "Cost drag / yr": res.costs.loc[x.index[0]:].sum() / years,
                   "Turnover / yr": res.turnover.loc[x.index[0]:].sum() / years}
    out = pd.DataFrame(rows).T
    out.index.name = "Cost (bps per side)"
    return out


def in_out_sample(runs: dict, rf, start=None, is_end=IS_END, oos_start=OOS_START) -> dict:
    """Pick the lookback with the best in-sample Sharpe; report it out of sample."""
    start = start or common_start(runs)
    is_sharpe = {L: sharpe(r.returns.loc[start:is_end], rf) for L, r in runs.items()}
    best = max(is_sharpe, key=is_sharpe.get)
    chosen = runs[best].returns
    return {
        "chosen_lookback": best,
        "is_sharpe_by_lookback": pd.Series(is_sharpe, name="IS Sharpe"),
        "table": pd.DataFrame({
            f"In-sample ({start:%Y-%m} to {pd.Timestamp(is_end):%Y-%m})":
                summary(chosen.loc[start:is_end], rf),
            f"Out-of-sample ({pd.Timestamp(oos_start):%Y-%m} to {chosen.index[-1]:%Y-%m})":
                summary(chosen.loc[oos_start:], rf),
        }).T,
    }
