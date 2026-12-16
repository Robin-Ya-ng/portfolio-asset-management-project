"""
regime.py
---------
Hamilton (1989) style two-state Markov regime-switching model with
Gaussian emissions and diagonal covariances, implemented from scratch
(EM / Baum-Welch in log space) so that the *filtered* state probabilities
can be produced month by month without any look-ahead.

Features used per month t:
    x_t = [ equity return_t / 0.04 , annualised realised vol_t / 0.15 ]

State 0 / 1 are labelled ex post: the state with the higher mean
emission variance is the "stress" state.

The class exposes:
    GaussianHMM.fit(X)            -> EM estimate
    GaussianHMM.filter_last(X)    -> P(state_T | x_1..x_T)  (filtered, no smoothing)
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.special import logsumexp


@dataclass
class GaussianHMM:
    n_states: int = 2
    n_iter: int = 60
    tol: float = 1e-6
    seed: int = 0

    pi: np.ndarray | None = None
    trans: np.ndarray | None = None      # A[i, j] = P(state_t=j | state_{t-1}=i)
    mu: np.ndarray | None = None         # (K, D)
    var: np.ndarray | None = None        # (K, D)
    loglik: float = -np.inf
    history: list = field(default_factory=list)

    # ---------------- emission probabilities ----------------
    def _log_emission(self, X: np.ndarray) -> np.ndarray:
        """Return T x K matrix of log emission densities."""
        T, D = X.shape
        out = np.empty((T, self.n_states))
        for k in range(self.n_states):
            diff = X - self.mu[k]
            ll = -0.5 * (D * np.log(2 * np.pi)
                         + np.sum(np.log(self.var[k]))
                         + np.sum(diff ** 2 / self.var[k], axis=1))
            out[:, k] = ll
        return out

    # ---------------- forward / backward ----------------
    def _forward(self, log_b: np.ndarray, log_pi: np.ndarray,
                 log_A: np.ndarray) -> tuple[np.ndarray, float]:
        T, K = log_b.shape
        log_alpha = np.empty((T, K))
        log_alpha[0] = log_pi + log_b[0]
        for t in range(1, T):
            log_alpha[t] = logsumexp(log_alpha[t - 1][:, None] + log_A, axis=0) + log_b[t]
        ll = logsumexp(log_alpha[-1])
        return log_alpha, float(ll)

    def _backward(self, log_b: np.ndarray, log_A: np.ndarray) -> np.ndarray:
        T, K = log_b.shape
        log_beta = np.zeros((T, K))
        for t in range(T - 2, -1, -1):
            log_beta[t] = logsumexp(log_A + log_b[t + 1][None, :]
                                    + log_beta[t + 1][None, :], axis=1)
        return log_beta

    # ---------------- EM ----------------
    def _init_params(self, X: np.ndarray, rng: np.random.Generator) -> None:
        T, D = X.shape
        order = np.argsort(X[:, 1])
        half = T // 2
        lo, hi = X[order[:half]], X[order[half:]]
        self.mu = np.vstack([lo.mean(0), hi.mean(0)])
        self.var = np.vstack([lo.var(0) + 1e-6, hi.var(0) + 1e-6])
        self.pi = np.array([0.7, 0.3]) + rng.uniform(-0.1, 0.1, 2)
        self.pi = self.pi / self.pi.sum()
        A = np.array([[0.93, 0.07], [0.12, 0.88]])
        self.trans = A + rng.uniform(0, 0.02, A.shape)
        self.trans = self.trans / self.trans.sum(1, keepdims=True)

    def fit(self, X: np.ndarray) -> "GaussianHMM":
        X = np.asarray(X, float)
        rng = np.random.default_rng(self.seed)
        best = None
        for restart in range(3):
            self._init_params(X, rng) if restart == 0 else self._perturb(X, rng)
            ll_old = -np.inf
            for it in range(self.n_iter):
                ll = self._em_step(X)
                self.history.append(ll)
                if ll - ll_old < self.tol:
                    break
                ll_old = ll
            if ll > (best.loglik if best is not None else -np.inf):
                best = GaussianHMM(n_states=self.n_states, n_iter=self.n_iter,
                                   seed=self.seed)
                best.pi, best.trans = self.pi.copy(), self.trans.copy()
                best.mu, best.var = self.mu.copy(), self.var.copy()
                best.loglik = ll
        # adopt best parameters
        self.pi, self.trans = best.pi, best.trans
        self.mu, self.var = best.mu, best.var
        self.loglik = best.loglik
        return self

    def _perturb(self, X: np.ndarray, rng: np.random.Generator) -> None:
        T, D = X.shape
        perm = rng.permutation(T)
        cut = T // 2
        a, b = X[perm[:cut]], X[perm[cut:]]
        self.mu = np.vstack([a.mean(0), b.mean(0)])
        self.var = np.vstack([a.var(0) + 1e-5, b.var(0) + 1e-5])
        self.pi = rng.uniform(0.2, 0.8, 2); self.pi /= self.pi.sum()
        self.trans = rng.uniform(0.05, 0.3, (2, 2))
        self.trans = self.trans / self.trans.sum(1, keepdims=True)

    def _em_step(self, X: np.ndarray) -> float:
        T, D = X.shape
        log_b = self._log_emission(X)
        log_pi = np.log(self.pi + 1e-300)
        log_A = np.log(self.trans + 1e-300)
        log_alpha, ll = self._forward(log_b, log_pi, log_A)
        log_beta = self._backward(log_b, log_A)
        log_gamma = log_alpha + log_beta
        log_gamma -= logsumexp(log_gamma, axis=1, keepdims=True)
        gamma = np.exp(log_gamma)

        # xi
        log_xi = (log_alpha[:-1][:, :, None] + log_A[None]
                  + log_b[1:][:, None, :] + log_beta[1:][:, None, :])
        log_xi -= logsumexp(log_xi.reshape(T - 1, -1), axis=1)[:, None, None]
        xi = np.exp(log_xi)

        self.pi = gamma[0] / gamma[0].sum()
        self.trans = xi.sum(0) / xi.sum(0).sum(1, keepdims=True)
        self.mu = (gamma.T @ X) / gamma.sum(0)[:, None]
        for k in range(self.n_states):
            diff = X - self.mu[k]
            self.var[k] = (gamma[:, k] @ (diff ** 2)) / gamma[:, k].sum()
        self.var = np.maximum(self.var, 1e-6)
        return ll

    # ---------------- filtering ----------------
    def filtered_probs(self, X: np.ndarray) -> np.ndarray:
        """P(state_t | x_1..x_t) for every t (no smoothing, causal)."""
        log_b = self._log_emission(np.asarray(X, float))
        log_alpha, _ = self._forward(log_b, np.log(self.pi + 1e-300),
                                     np.log(self.trans + 1e-300))
        log_gamma = log_alpha - logsumexp(log_alpha, axis=1, keepdims=True)
        return np.exp(log_gamma)

    def filter_last(self, X: np.ndarray) -> np.ndarray:
        return self.filtered_probs(X)[-1]

    @property
    def stress_state(self) -> int:
        """Index of the higher-variance (stress) state."""
        return int(np.argmax(self.var.mean(axis=1)))


# --------------------------------------------------------------------------
# Monthly feature construction and walk-forward regime probability
# --------------------------------------------------------------------------
def monthly_features(returns, prices, equity="SPY") -> "pd.DataFrame":
    import pandas as pd
    m_ret = returns[equity].resample("ME").sum()
    m_vol = returns[equity].resample("ME").std() * np.sqrt(252)
    df = pd.DataFrame({"ret": m_ret, "vol": m_vol}).dropna()
    df["x1"] = df["ret"] / 0.04
    df["x2"] = df["vol"] / 0.15
    return df


def walk_forward_stress_prob(features, refit_every: int = 12,
                             window: int = 60, min_window: int = 36,
                             smooth: float = 3.0) -> "pd.Series":
    """Refit the HMM periodically on a trailing window and produce the
    *filtered* stress probability for each month without look-ahead.

    The filtered probability is then smoothed with a causal EWMA
    (halflife = `smooth` months) to damp regime whipsaw at the allocation
    stage; the smoothing only uses information available at time t.
    """
    import pandas as pd
    X = features[["x1", "x2"]].values
    idx = features.index
    probs = pd.Series(index=idx, dtype=float)
    model = None
    anchor = 0
    for i in range(len(idx)):
        avail = i + 1
        if avail < min_window:
            probs.iloc[i] = np.nan
            continue
        need_refit = model is None or (i - anchor) >= refit_every
        if need_refit:
            lo = max(0, avail - window)
            model = GaussianHMM().fit(X[lo:avail])
            anchor = i
            start = lo
        p = model.filtered_probs(X[start:avail])[-1]
        probs.iloc[i] = p[model.stress_state]
    if smooth and smooth > 0:
        probs = probs.ewm(halflife=smooth, min_periods=1).mean()
    return probs
