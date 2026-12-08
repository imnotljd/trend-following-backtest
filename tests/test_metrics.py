"""Metrics on series whose answers are known in closed form."""
import numpy as np
import pandas as pd
import pytest

from metrics import (ann_vol, cagr, calendar_returns, calmar, compound, correlation,
                     max_drawdown, sharpe, year_table)


def series(values, start="2020-01-01"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values)), dtype=float)


def nav_to_returns(nav):
    nav = np.asarray(nav, float)
    return series(np.r_[nav[0] / 1.0 - 1, nav[1:] / nav[:-1] - 1])


def test_cagr_constant_daily_return():
    r = series([0.001] * 504)                      # exactly two years
    assert cagr(r) == pytest.approx(1.001 ** 252 - 1)


def test_cagr_of_doubling_over_one_year():
    r = series([2 ** (1 / 252) - 1] * 252)
    assert cagr(r) == pytest.approx(1.0)


def test_vol_of_alternating_series():
    r = series([0.01, -0.01] * 126)
    expected = np.std([0.01, -0.01] * 126, ddof=1) * np.sqrt(252)
    assert ann_vol(r) == pytest.approx(expected)
    assert ann_vol(r) == pytest.approx(0.01 * np.sqrt(252), rel=1e-2)


def test_sharpe_known_value_and_rf():
    r = series([0.002, 0.0] * 126)                 # mean 0.001, sd ~0.001
    sd = np.std([0.002, 0.0] * 126, ddof=1)
    assert sharpe(r) == pytest.approx(0.001 / sd * np.sqrt(252))
    rf = series([0.001] * 252)                     # rf equal to the mean
    assert sharpe(r, rf) == pytest.approx(0.0, abs=1e-12)


def test_max_drawdown_known_path():
    r = nav_to_returns([1.0, 1.2, 0.9, 1.3, 1.04])
    # peak 1.2 -> trough 0.9 is -25%; 1.3 -> 1.04 is -20%
    assert max_drawdown(r) == pytest.approx(-0.25)


def test_drawdown_counts_initial_capital():
    r = nav_to_returns([0.8, 0.9, 1.1])
    assert max_drawdown(r) == pytest.approx(-0.2)


def test_calmar_is_cagr_over_drawdown():
    r = nav_to_returns(np.r_[np.linspace(1, 0.8, 100), np.linspace(0.8, 1.5, 404)])
    assert calmar(r) == pytest.approx(cagr(r) / 0.2)


def test_monthly_compounding_and_calendar_years():
    idx = pd.bdate_range("2021-01-01", "2022-12-31")
    r = pd.Series(0.0, index=idx)
    r.loc["2021-03-15"] = 0.10
    r.loc["2021-03-16"] = 0.10
    r.loc["2022-07-01"] = -0.5
    m = compound(r, "M")
    assert m.loc["2021-03-31"] == pytest.approx(0.21)
    y = calendar_returns(r)
    assert y.loc[2021] == pytest.approx(0.21) and y.loc[2022] == pytest.approx(-0.5)


def test_year_table_flags_partial_year():
    r = pd.Series(0.001, index=pd.bdate_range("2008-02-01", "2009-12-31"))
    t = year_table({"A": r}, [2008, 2009])
    assert t.index[0] == "2008 (from 01 Feb)" and t.index[1] == "2009"


def test_correlation_of_scaled_copy_is_one():
    rng = np.random.default_rng(0)
    a = series(rng.normal(0, 0.01, 500))
    assert correlation(a, 3 * a) == pytest.approx(1.0)
    assert correlation(a, -a) == pytest.approx(-1.0)
    # monthly compounding is slightly non-linear, so only approximately -1
    assert correlation(a, -a, "M") == pytest.approx(-1.0, abs=1e-2)
