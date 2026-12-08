"""Sizing, costs and an end-to-end sanity check."""
import numpy as np
import pandas as pd
import pytest

from backtest import Config, fixed_mix, run_strategy, simulate
from data import synthetic_prices, synthetic_rf
from metrics import ann_vol, sharpe
from portfolio import ex_ante_vol, scale_to_target, trading_cost


def test_uncorrelated_assets_get_equal_risk_and_hit_target():
    s = np.array([1, -1, 1, 1])
    v = np.array([0.10, 0.20, 0.10, 0.40])
    C = np.eye(4)
    w = scale_to_target(s, v, C, target_vol=0.10, max_leverage=None)
    np.testing.assert_allclose(w, [0.5, -0.25, 0.5, 0.125])      # k = 0.10 / sqrt(4)
    np.testing.assert_allclose(np.abs(w) * v, 0.05)               # equal risk per asset
    assert ex_ante_vol(w, v, C) == pytest.approx(0.10)


def test_perfectly_correlated_same_direction_bets_are_scaled_down():
    s, v = np.ones(4), np.full(4, 0.10)
    w = scale_to_target(s, v, np.ones((4, 4)), target_vol=0.10, max_leverage=None)
    np.testing.assert_allclose(w, 0.25)                            # behaves like one asset


def test_opposite_bets_on_correlated_assets_hedge_each_other():
    s, v = np.array([1, -1]), np.array([0.1, 0.1])
    C = np.array([[1, 0.8], [0.8, 1]])
    w = scale_to_target(s, v, C, target_vol=0.10, max_leverage=None)
    assert ex_ante_vol(w, v, C) == pytest.approx(0.10)
    assert np.abs(w).sum() > 2 * 0.10 / 0.1 / np.sqrt(2)          # more leverage than if uncorrelated


def test_leverage_cap():
    w = scale_to_target(np.ones(3), np.full(3, 0.02), np.eye(3), 0.10, max_leverage=2.0)
    assert np.abs(w).sum() == pytest.approx(2.0)


def test_cost_of_flipping_a_position():
    assert trading_cost(np.array([-2.0]), cost_bps=5) == pytest.approx(2 * 5e-4)
    idx = pd.bdate_range("2020-01-01", periods=4)
    px = pd.DataFrame({"A": 100.0}, index=idx)
    trades = pd.DataFrame({"A": [1.0, -1.0]}, index=idx[[0, 2]])
    res = simulate(px, trades, cost_bps=10)
    # day 0: buy 1.0 of NAV, pay 10 bps -> NAV 0.999 but holding still 1.0
    # day 2: go from +1.0 to -0.999 -> traded 1.999
    assert res.turnover.tolist() == pytest.approx([1.0, 1.999 / 0.999])
    assert res.nav.iloc[-1] == pytest.approx(0.999 - 1.999e-3)


def test_cash_and_leverage_financed_at_rf():
    idx = pd.bdate_range("2020-01-01", periods=3)
    px = pd.DataFrame({"A": [100.0, 101.0, 102.01]}, index=idx)   # +1% a day
    rf = pd.Series(0.0002, index=idx)
    res = simulate(px, pd.DataFrame({"A": [2.0]}, index=idx[:1]), rf)
    # 2x levered: rf + 2 * (r - rf) on the first day after the trade
    assert res.returns.iloc[1] == pytest.approx(0.0002 + 2 * (0.01 - 0.0002))


def test_fixed_mix_rebalances_monthly():
    px = synthetic_prices(start="2015-01-01", end="2015-12-31", seed=3, late_listings={})
    res = fixed_mix(px, {"SPY": 0.6, "IEF": 0.4}, "2015-01-02")
    month_ends = res.weights.groupby(res.weights.index.to_period("M")).tail(1)
    np.testing.assert_allclose(month_ends["SPY"], 0.6)


def test_realised_vol_close_to_target_and_trend_is_captured():
    """On strongly trending synthetic data TSMOM should make money at ~10% vol."""
    rng = np.random.default_rng(7)
    idx = pd.bdate_range("2005-01-01", "2020-12-31")
    k = 8
    vols = rng.uniform(0.05, 0.25, k)
    regime = np.repeat(rng.choice([-1, 1], (len(idx) // 500 + 1, k)), 500, axis=0)[: len(idx)]
    r = regime * 0.8 * vols / 252 + rng.standard_normal((len(idx), k)) * vols / np.sqrt(252)
    px = pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=list("ABCDEFGH"))
    rf = synthetic_rf(idx, 0.0)
    res = run_strategy(px, rf, Config(max_leverage=None))
    assert ann_vol(res.returns) == pytest.approx(0.10, abs=0.02)
    assert sharpe(res.returns, rf) > 0.5
