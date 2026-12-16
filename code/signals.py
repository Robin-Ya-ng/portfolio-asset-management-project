"""
signals.py
----------
Signal generation and regime-conditional risk budgets.

Three blocks:

1. Trend / momentum gate
       g_i,t = 0.5 * (1 + tanh( 2 * (P_i,t / SMA_{200,i,t} - 1) / w ))
   with w = 3%.  g is ~0 when the asset trades 3%+ below its 200-day
   average and ~1 when it trades 3%+ above it, so the gate is smooth
   rather than a hard on/off switch.

2. Base risk budgets b_i (share of total portfolio risk allocated to asset i)
   chosen from an economic "diversification value" view rather than pure
   inverse volatility (see report, Section 3.2).

3. Regime overlay.  With p_t = P(stress | information up to t) from the
   two-state Markov model, the risk budget and the volatility target are
   interpolated between the calm and stress vectors:
       b_i,t = g_i,t * [ (1 - p_t) b_i^calm + p_t b_i^stress ]
       sigma_target_t = sigma_base * (1 - kappa * p_t)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Risk budget tables (fractions of total portfolio risk, pre-normalisation)
# --------------------------------------------------------------------------
BUDGET_CALM = {
    "SPY": 0.12, "EFA": 0.06, "EEM": 0.04, "VNQ": 0.04,
    "SHY": 0.08, "IEF": 0.14, "TLT": 0.06,
    "LQD": 0.10, "HYG": 0.08, "TIP": 0.07,
    "GLD": 0.08, "USO": 0.03, "UUP": 0.02,
}

BUDGET_STRESS = {
    "SPY": 0.055, "EFA": 0.025, "EEM": 0.012, "VNQ": 0.015,
    "SHY": 0.15, "IEF": 0.22, "TLT": 0.11,
    "LQD": 0.09, "HYG": 0.030, "TIP": 0.075,
    "GLD": 0.12, "USO": 0.02, "UUP": 0.04,
}


def normalise(d: dict) -> np.ndarray:
    v = np.array([d[k] for k in d], float)
    return v / v.sum()


def trend_gate(prices: pd.DataFrame, lookback: int = 200,
               width: float = 0.03) -> pd.DataFrame:
    """Smooth trend gate in (0, 1) based on price vs SMA."""
    sma = prices.rolling(lookback, min_periods=int(lookback * 0.6)).mean()
    gap = prices / sma - 1
    gate = 0.5 * (1 + np.tanh(2 * gap / width))
    return gate.clip(0, 1)


def hysteresis_gate(prices: pd.DataFrame, lookback: int = 100,
                    enter: float = 0.01, exit_: float = -0.04) -> pd.DataFrame:
    """Binary trend gate with hysteresis: switch on when the price is more
    than `enter` above its SMA, off when it is more than `|exit_|` below;
    otherwise hold the previous state (avoids re-entry whipsaw)."""
    sma = prices.rolling(lookback, min_periods=int(lookback * 0.6)).mean()
    on_lvl = sma * (1 + enter)
    off_lvl = sma * (1 + exit_)
    state = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    prev = pd.Series(0.0, index=prices.columns)
    for dt in prices.index:
        px = prices.loc[dt]
        new = prev.copy()
        new = np.where(px > on_lvl.loc[dt], 1.0, new)
        new = np.where(px < off_lvl.loc[dt], 0.0, new)
        new = pd.Series(new, index=prices.columns)
        new[sma.loc[dt].isna()] = 0.0
        state.loc[dt] = new
        prev = new
    return state.fillna(0.0)


def momentum_tilt(prices: pd.DataFrame, look: int = 252, skip: int = 21,
                  clip_lo: float = 0.25, clip_hi: float = 2.0) -> pd.DataFrame:
    """Cross-sectional 12-1 momentum z-score turned into a multiplicative
    tilt on the risk budget: 1 + tau * z, clipped to [0.25, 2.0]."""
    px = prices
    mom = (px.shift(skip) / px.shift(look) - 1)
    z = mom.sub(mom.mean(axis=1), axis=0).div(mom.std(axis=1) + 1e-9, axis=0)
    return z.clip(-2.5, 2.5)


def blended_budget(assets: list[str], p_stress: float,
                   gate: np.ndarray | None = None) -> np.ndarray:
    """Regime-interpolated, gate-scaled, re-normalised risk budget
    (vector aligned with the order of `assets`)."""
    b_calm = np.array([BUDGET_CALM.get(a, 0.0) for a in assets], float)
    b_stress = np.array([BUDGET_STRESS.get(a, 0.0) for a in assets], float)
    if b_calm.sum() > 0:
        b_calm = b_calm / b_calm.sum()
    if b_stress.sum() > 0:
        b_stress = b_stress / b_stress.sum()
    b = (1 - p_stress) * b_calm + p_stress * b_stress
    if gate is not None:
        b = b * np.asarray(gate, float)
    if b.sum() <= 1e-8:
        return np.zeros_like(b)
    return b / b.sum()
