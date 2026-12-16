"""
backtest.py
-----------
Walk-forward backtest engine.

Timeline convention (no look-ahead):
    * signals are computed at the close of the last trading day of month m
      using data up to and including that day;
    * the resulting target weights are executed at the close of the *next*
      trading day;
    * daily P&L between rebalances uses drifted weights, so the position
      earns its own returns.

Costs: 10bp of traded notional (round-trip) plus a 25bp funding spread
when the strategy runs gross exposure above 100% of NAV.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from optimizer import (cap_weights, portfolio_vol, risk_budget_weights,
                       scale_to_target)
from signals import blended_budget, trend_gate

TRADING_DAYS = 252


@dataclass
class Config:
    first_month: str = "2007-01"
    target_vol: float = 0.08
    lev_cap: float = 1.00
    nav_cap: float = 0.15
    lam: float = 0.02
    cost_bps: float = 10.0
    funding_spread: float = 0.0025
    trend_look: int = 100
    trend_width: float = 0.03
    use_regime: bool = True
    use_trend: bool = True
    use_vol_target: bool = True
    vol_target_kappa: float = 0.35      # sigma_target cut in stress
    use_dd_control: bool = True
    dd_soft: float = 0.08
    dd_hard: float = 0.16
    dd_floor: float = 0.60
    cov_window: int = 252
    min_obs: int = 120
    regime_min: int = 36
    regime_window: int = 60
    regime_refit: int = 12
    rebalance: str = "M"                # "M" monthly, "Q" quarterly
    tilt_tau: float = 0.40              # strength of momentum tilt on budgets
    gate_mode: str = "binary"           # "smooth" tanh gate or "binary" hysteresis
    gate_enter: float = 0.01
    gate_exit: float = -0.04
    extra: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# Covariance
# --------------------------------------------------------------------------
def shrink_cov(rets: pd.DataFrame) -> np.ndarray:
    """Ledoit-Wolf shrunk covariance, annualised."""
    X = rets.dropna().values
    lw = LedoitWolf().fit(X)
    return lw.covariance_ * TRADING_DAYS


# --------------------------------------------------------------------------
# Signals -> weights
# --------------------------------------------------------------------------
def compute_target_weights(date: pd.Timestamp, prices: pd.DataFrame,
                           rets: pd.DataFrame, gate: pd.DataFrame,
                           stress_prob: pd.Series, cfg: Config,
                           prev_w: np.ndarray | None = None,
                           dd: float = 0.0,
                           tilt: pd.DataFrame | None = None):
    assets = list(prices.columns)
    hist = rets.loc[:date].tail(cfg.cov_window)
    n_obs = hist.notna().sum()
    avail = [a for a in assets if n_obs.get(a, 0) >= cfg.min_obs
             and np.isfinite(prices.at[date, a])]
    if len(avail) < 4:
        return None
    idx = [assets.index(a) for a in avail]
    cov = shrink_cov(hist[avail])

    # regime probability (monthly, causal)
    month = pd.Period(date, freq="M")
    p = 0.0
    if cfg.use_regime and len(stress_prob.dropna()) > 0:
        p = float(stress_prob.dropna().asof(pd.Timestamp(month.end_time)))

    g = gate.loc[date, avail].values if cfg.use_trend else np.ones(len(avail))
    b = blended_budget(avail, p, g)
    if b.sum() <= 0:
        return np.zeros(len(assets))

    if cfg.tilt_tau > 0 and tilt is not None:
        z = tilt.loc[date, avail].values
        z = np.where(np.isfinite(z), z, 0.0)
        b = b * np.clip(1 + cfg.tilt_tau * z, 0.25, 2.0)
        b = b / b.sum()

    w_ref = None
    if prev_w is not None and prev_w.sum() > 0:
        w_ref = prev_w[idx] / prev_w[idx].sum()

    unit_cap = max(cfg.nav_cap * 0.85, 0.03)
    w_unit = risk_budget_weights(cov, b, w_ref=w_ref, lam=cfg.lam, cap=unit_cap)

    target = cfg.target_vol * (1 - cfg.vol_target_kappa * p)
    if cfg.use_vol_target:
        w, k = scale_to_target(w_unit, cov, target, cfg.lev_cap)
    else:
        w, k = w_unit.copy(), 1.0

    # NAV cap with water-filling, then re-scale if there is spare room
    for _ in range(3):
        w = cap_weights(w, cfg.nav_cap)
        if not cfg.use_vol_target:
            break
        vol = portfolio_vol(w, cov)
        gross = w.sum()
        if vol > 1e-8 and (target - vol) / target > 0.02 and gross < 0.99 * cfg.lev_cap:
            k2 = min(target / vol, cfg.lev_cap / gross)
            w = w * k2
        else:
            break

    # drawdown throttle applied last so that it is not undone by re-scaling
    if cfg.use_dd_control and dd < -cfg.dd_soft:
        if dd <= -cfg.dd_hard:
            m = cfg.dd_floor
        else:
            m = 1 - (1 - cfg.dd_floor) * (abs(dd) - cfg.dd_soft) / (cfg.dd_hard - cfg.dd_soft)
        w = w * m

    full = np.zeros(len(assets))
    full[idx] = w
    return full


# --------------------------------------------------------------------------
# Execution engine
# --------------------------------------------------------------------------
def build_schedule(prices: pd.DataFrame, cfg: Config) -> list[pd.Timestamp]:
    idx = pd.Series(prices.index, index=prices.index)
    month_ends = idx.groupby(pd.Grouper(freq="ME")).max().dropna()
    dates = pd.DatetimeIndex(month_ends.values)
    dates = dates[dates >= pd.Timestamp(cfg.first_month) + pd.offsets.MonthEnd(0)]
    if cfg.rebalance.upper() == "Q":
        dates = dates[[d.month in (3, 6, 9, 12) for d in dates]]
    return list(dates)


def run_engine(prices: pd.DataFrame, rets: pd.DataFrame,
               weight_fn, rf_daily: pd.Series, cfg: Config,
               start: pd.Timestamp | None = None,
               schedule: list[pd.Timestamp] | None = None) -> dict:
    """Execute a signal schedule day by day.

    weight_fn(date, prev_w, current_drawdown) -> target weights (NAV
    fractions).  Signals are formed at the close of `date` and the resulting
    trades are executed at the close of the following trading day.
    """
    assets = list(prices.columns)
    cal = prices.index
    schedule = schedule or build_schedule(prices, cfg)
    start = start or min(schedule)
    cal = cal[cal >= start]
    sched = set(pd.DatetimeIndex(schedule).intersection(cal))

    nav = 1.0
    peak = 1.0
    pos_w = np.zeros(len(assets))
    navs, gross, pending = [], [], None
    target_log, exec_log = {}, {}
    cost_hist, turn_hist = [], []

    R = rets.reindex(cal).fillna(0).values
    rf = rf_daily.reindex(cal).fillna(0).values

    for i, date in enumerate(cal):
        r = R[i]
        # 1) execute yesterday's signal at today's close
        if pending is not None:
            d_trade = float(np.abs(pending - pos_w).sum())
            cost = cfg.cost_bps / 1e4 * d_trade
            nav *= (1 - cost)
            cost_hist.append((date, cost))
            turn_hist.append((date, d_trade))
            pos_w = pending.copy()
            exec_log[date] = pos_w.copy()
            pending = None

        # 2) mark to market
        port_r = float(pos_w @ r)
        cash = 1 - pos_w.sum()
        rate = rf[i] if cash >= 0 else rf[i] - cfg.funding_spread / TRADING_DAYS
        port_r += cash * rate
        nav *= (1 + port_r)
        peak = max(peak, nav)
        dd = nav / peak - 1
        navs.append(nav)
        gross.append(pos_w.sum())

        # 3) new signal at month end
        if date in sched:
            w = weight_fn(date, pos_w, dd)
            if w is not None:
                pending = np.asarray(w, float)
                target_log[date] = pending.copy()

        # 4) drift weights to the close
        if port_r != -1:
            pos_w = pos_w * (1 + r) / (1 + port_r)

    out = pd.DataFrame({"nav": navs, "gross": gross}, index=cal)
    out["ret"] = out["nav"].pct_change()
    out.loc[out.index[0], "ret"] = out["nav"].iloc[0] - 1
    out["drawdown"] = out["nav"] / out["nav"].cummax() - 1
    out.attrs["costs"] = pd.Series(dict(cost_hist))
    out.attrs["turnover"] = pd.Series(dict(turn_hist))
    out.attrs["weights"] = pd.DataFrame(
        [exec_log[d] for d in sorted(exec_log)], index=sorted(exec_log),
        columns=assets)
    return out
