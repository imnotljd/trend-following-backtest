"""Position sizing: volatility scaling per asset, then a portfolio volatility target.

Step 1 (per asset): divide each signal by the asset's ex-ante volatility, so
every position carries roughly the same risk (as in MOP 2012).
Step 2 (portfolio): scale all positions by one factor so that the ex-ante
portfolio volatility equals ``target_vol``. Vols use a short window (they
move fast); correlations use a longer one (they are noisy).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices / prices.shift(1) - 1


def estimate_vol(returns: pd.DataFrame, method: str = "ewma", window: int = 60) -> pd.DataFrame:
    """Annualised ex-ante volatility using returns up to and including each day.

    ``ewma`` uses a centre of mass of ``window`` days (the MOP 2012 choice);
    ``rolling`` is a plain ``window``-day standard deviation.
    """
    if method == "ewma":
        vol = returns.ewm(com=window, min_periods=window).std()
    elif method == "rolling":
        vol = returns.rolling(window, min_periods=window).std()
    else:
        raise ValueError(f"Unknown vol method: {method!r}")
    return vol * np.sqrt(TRADING_DAYS)


def scale_to_target(signs: np.ndarray, vols: np.ndarray, corr: np.ndarray,
                    target_vol: float = 0.10, max_leverage: float | None = 3.0) -> np.ndarray:
    """Weights (fractions of NAV) for one rebalance date.

    Raw position i is signs[i] / vols[i], i.e. 100% annualised vol per asset.
    With D = diag(vols), the raw portfolio's vol is sqrt(s' C s), so one scalar
    brings it to ``target_vol``. Gross leverage is then capped.
    """
    signs, vols = np.asarray(signs, float), np.asarray(vols, float)
    unit_port_vol = float(np.sqrt(max(signs @ corr @ signs, 1e-12)))
    w = (target_vol / unit_port_vol) * signs / vols
    gross = np.abs(w).sum()
    if max_leverage is not None and gross > max_leverage:
        w *= max_leverage / gross
    return w


def vol_target_weights(signals: pd.DataFrame, prices: pd.DataFrame, *,
                       vol_method: str = "ewma", vol_window: int = 60,
                       corr_window: int = 252, min_corr_obs: int = 60,
                       target_vol: float = 0.10,
                       max_leverage: float | None = 3.0) -> pd.DataFrame:
    """Target weights on each signal date, using data up to that date only."""
    rets = daily_returns(prices)
    vols = estimate_vol(rets, vol_method, vol_window)
    out = pd.DataFrame(0.0, index=signals.index, columns=signals.columns)

    for t in signals.index:
        s, v = signals.loc[t], vols.loc[t]
        live = s.notna() & v.notna() & (v > 0) & (s != 0)
        if not live.any():
            continue
        names = live[live].index
        window = rets.loc[:t, names].iloc[-corr_window:]
        corr = window.corr(min_periods=min_corr_obs).fillna(0.0).to_numpy(copy=True)
        np.fill_diagonal(corr, 1.0)
        out.loc[t, names] = scale_to_target(s[names].to_numpy(), v[names].to_numpy(),
                                            corr, target_vol, max_leverage)
    return out


def ex_ante_vol(weights: np.ndarray, vols: np.ndarray, corr: np.ndarray) -> float:
    """sqrt(w' D C D w): the portfolio vol implied by the risk model."""
    x = np.asarray(weights) * np.asarray(vols)
    return float(np.sqrt(x @ corr @ x))


def trading_cost(trade: np.ndarray, cost_bps: float) -> float:
    """Cost of a rebalance, as a fraction of NAV: bps per side times |traded|."""
    return cost_bps / 1e4 * float(np.abs(trade).sum())
