"""Look-ahead bias tests.

Idea: anything decided at date t must not change if every price after t is
replaced with something else. We keep the calendar and overwrite the prices
after a cutoff with a different random path, then require identical results
up to the cutoff. A deliberately leaky signal is included to prove the test
can actually fail.
"""
import numpy as np
import pandas as pd
import pytest

from backtest import Config, run_strategy, schedule_trades, simulate, strategy_targets
from signals import ma_crossover_signal, month_end_dates, tsmom_signal


def scramble_after(prices: pd.DataFrame, cutoff, seed: int = 99) -> pd.DataFrame:
    """Replace every price strictly after ``cutoff`` with a different random path."""
    out = prices.copy()
    after = out.index > pd.Timestamp(cutoff)
    rng = np.random.default_rng(seed)
    shock = np.exp(np.cumsum(rng.normal(0, 0.03, (after.sum(), out.shape[1])), axis=0))
    out.loc[after] = out.loc[after].to_numpy() * shock
    return out


def assert_same_up_to(a: pd.DataFrame | pd.Series, b, cutoff) -> None:
    cutoff = pd.Timestamp(cutoff)
    pd.testing.assert_frame_equal(pd.DataFrame(a.loc[:cutoff]), pd.DataFrame(b.loc[:cutoff]))


@pytest.fixture(params=["2009-06-30", "2011-03-31", "2013-10-31"])
def cutoff(request, prices):
    # snap to the actual last trading day of that month in the index
    me = month_end_dates(prices.index)
    return me[me <= pd.Timestamp(request.param)][-1]


@pytest.mark.parametrize("lookback", [1, 3, 6, 12])
def test_tsmom_signal_ignores_future(prices, rf, cutoff, lookback):
    fut = scramble_after(prices, cutoff)
    assert_same_up_to(tsmom_signal(prices, lookback, rf), tsmom_signal(fut, lookback, rf), cutoff)


def test_ma_signal_ignores_future(prices, cutoff):
    fut = scramble_after(prices, cutoff)
    assert_same_up_to(ma_crossover_signal(prices), ma_crossover_signal(fut), cutoff)


@pytest.mark.parametrize("signal", ["tsmom", "ma"])
def test_target_weights_ignore_future(prices, rf, cutoff, signal):
    cfg = Config(signal=signal)
    fut = scramble_after(prices, cutoff)
    _, tw = strategy_targets(prices, rf, cfg)
    _, tw_fut = strategy_targets(fut, rf, cfg)
    assert_same_up_to(tw, tw_fut, cutoff)


def test_trade_executed_on_t_plus_1_is_decided_at_t(prices, rf, cutoff):
    """Scramble from t+1 onwards: the trade done on t+1 must not move."""
    cfg = Config()
    fut = scramble_after(prices, cutoff)
    a = run_strategy(prices, rf, cfg)
    b = run_strategy(fut, rf, cfg)
    t_plus_1 = prices.index[prices.index.get_loc(cutoff) + 1]
    pd.testing.assert_series_equal(a.trades.loc[t_plus_1], b.trades.loc[t_plus_1])


def test_backtest_path_ignores_future(prices, rf, cutoff):
    cfg = Config()
    fut = scramble_after(prices, cutoff)
    a, b = run_strategy(prices, rf, cfg), run_strategy(fut, rf, cfg)
    assert_same_up_to(a.returns, b.returns, cutoff)
    assert_same_up_to(a.weights, b.weights, cutoff)
    # and the scramble really did change later results
    assert not a.returns.loc[cutoff:].equals(b.returns.loc[cutoff:])


def test_leaky_signal_is_caught(prices, rf, cutoff):
    """Canary: a signal that peeks one month ahead must fail the same check."""
    def leaky(px):
        return tsmom_signal(px, 12, rf).shift(-1)

    fut = scramble_after(prices, cutoff)
    with pytest.raises(AssertionError):
        assert_same_up_to(leaky(prices), leaky(fut), cutoff)


# --------------------------------------------------------------------------- #
# Timing: which day's return does a trade earn?
# --------------------------------------------------------------------------- #
def _one_asset(returns: list[float]) -> pd.DataFrame:
    idx = pd.bdate_range("2020-01-01", periods=len(returns))
    return pd.DataFrame({"A": 100 * np.cumprod(1 + np.array(returns))}, index=idx)


def test_trade_does_not_earn_its_own_day():
    # day 2: +10% jump; buy at close of day 2; day 3: -5%
    px = _one_asset([0, 0, 0.10, -0.05, 0])
    trades = pd.DataFrame({"A": [1.0]}, index=[px.index[2]])
    res = simulate(px, trades)
    assert res.returns.loc[px.index[2]] == pytest.approx(0.0)
    assert res.returns.loc[px.index[3]] == pytest.approx(-0.05)


def test_schedule_trades_shifts_by_exec_delay():
    idx = pd.bdate_range("2020-01-01", periods=10)
    sig = pd.DataFrame({"A": [1.0, -1.0]}, index=[idx[2], idx[9]])
    out = schedule_trades(sig, idx, exec_delay=1)
    assert list(out.index) == [idx[3]]          # last signal has no next day
    out0 = schedule_trades(sig, idx, exec_delay=0)
    assert list(out0.index) == [idx[2], idx[9]]
