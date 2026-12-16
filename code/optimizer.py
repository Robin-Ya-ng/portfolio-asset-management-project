"""
optimizer.py
------------
Risk-budgeted portfolio construction with a turnover penalty and realistic
constraints.

Given a covariance matrix Sigma (annualised) and a risk-budget vector b
(summing to one), the *unit* portfolio solves

    min_w  0.5 w' Sigma w - sum_i b_i log(w_i) + 0.5 * lam ||w - w_ref||^2
    s.t.   sum_i w_i = 1 ,   0 <= w_i <= cap_unit

The first two terms alone give the classical risk-budgeting (risk parity)
solution in which each asset contributes exactly b_i of total portfolio
risk:   w_i (Sigma w)_i / (w' Sigma w) = b_i  for all i.
The quadratic term is the transaction-cost proxy: lam is calibrated so that
its marginal cost equals the round-trip trading cost (see report 3.3).

The unit solution is then scaled by k to hit a volatility target,
    k = min( sigma_target / sqrt(w' Sigma w), leverage_cap )
and NAV weights are capped with a water-filling routine, leaving any
residual in cash.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def risk_budget_weights(cov: np.ndarray, budget: np.ndarray,
                        w_ref: np.ndarray | None = None,
                        lam: float = 0.0, cap: float = 0.12,
                        floor: float = 1e-4) -> np.ndarray:
    n = len(budget)
    active = budget > 0
    if active.sum() == 0:
        return np.zeros(n)

    w0 = np.zeros(n)
    w0[active] = budget[active]
    if w_ref is not None:
        w0 = np.where(active, np.maximum(w_ref, floor), 0.0)
        if w0.sum() <= 0:
            w0[active] = budget[active]
    w0 = w0 / w0.sum() if w0.sum() > 0 else w0

    Sig = cov

    def obj(w):
        rb = 0.5 * w @ Sig @ w
        with np.errstate(divide="ignore"):
            lp = -np.sum(budget[active] * np.log(np.maximum(w[active], 1e-12)))
        pen = 0.0 if w_ref is None or lam == 0 else 0.5 * lam * np.sum((w - w_ref) ** 2)
        return rb + lp + pen

    def grad(w):
        g = Sig @ w
        g[active] -= budget[active] / np.maximum(w[active], 1e-12)
        if w_ref is not None and lam > 0:
            g += lam * (w - w_ref)
        return g

    bounds = [(0.0, cap) if not a else (floor, cap) for a in active]
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(n)}]
    res = minimize(obj, w0, jac=grad, bounds=bounds, constraints=cons,
                   method="SLSQP", options={"maxiter": 400, "ftol": 1e-12})
    w = np.clip(res.x, 0, cap)
    if w.sum() <= 0:
        return np.zeros(n)
    return w / w.sum()


def portfolio_vol(w: np.ndarray, cov: np.ndarray) -> float:
    return float(np.sqrt(max(w @ cov @ w, 1e-16)))


def scale_to_target(w_unit: np.ndarray, cov: np.ndarray,
                    sigma_target: float, leverage_cap: float) -> tuple[np.ndarray, float]:
    vol_u = portfolio_vol(w_unit, cov)
    if vol_u <= 1e-8:
        return np.zeros_like(w_unit), 0.0
    k = min(sigma_target / vol_u, leverage_cap)
    return w_unit * k, k


def cap_weights(w: np.ndarray, cap: float, max_iter: int = 60) -> np.ndarray:
    """Water-filling cap: assets above `cap` are pinned, the excess is
    redistributed proportionally to the remaining assets, iterating until
    every NAV weight is below the cap (gross exposure may fall below 1)."""
    w = np.maximum(w, 0).astype(float).copy()
    for _ in range(max_iter):
        over = w > cap + 1e-10
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        room = ~over
        if room.sum() == 0:
            break
        # redistribute the excess pro rata to the un-capped assets
        w[room] = w[room] + excess * w[room] / max(w[room].sum(), 1e-12)
    return w


def risk_contributions(w: np.ndarray, cov: np.ndarray) -> np.ndarray:
    vol = portfolio_vol(w, cov)
    if vol <= 1e-8:
        return np.zeros_like(w)
    return w * (cov @ w) / vol ** 2
