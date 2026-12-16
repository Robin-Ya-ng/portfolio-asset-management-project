"""
metrics.py
----------
Performance, risk and attribution metrics for daily strategy returns.

All functions take daily simple (or log) returns and an annualisation
factor.  The risk free rate is supplied as a daily rate series so that
Sharpe ratios, CAPM and Fama-French regressions use the correct short
rate for each date rather than a constant.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm

TRADING_DAYS = 252


# --------------------------------------------------------------------------
# Core statistics
# --------------------------------------------------------------------------
def nav_from_returns(ret: pd.Series) -> pd.Series:
    return (1 + ret.fillna(0)).cumprod()


def drawdown(nav: pd.Series) -> pd.Series:
    return nav / nav.cummax() - 1


def drawdown_details(nav: pd.Series) -> dict:
    dd = drawdown(nav)
    if dd.empty:
        return {}
    trough = dd.idxmin()
    peak = nav.loc[:trough].idxmax()
    # length of the longest underwater spell
    under = dd < 0
    longest, cur, start = 0, 0, None
    for dt, flag in under.items():
        if flag:
            cur += 1
            start = dt if start is None else start
            longest = max(longest, cur)
        else:
            cur, start = 0, None
    recovery = nav.loc[trough:][nav.loc[trough:] >= nav.loc[peak]]
    rec_date = recovery.index[0] if len(recovery) else pd.NaT
    return {
        "max_dd": float(dd.min()),
        "peak": peak, "trough": trough, "recovery": rec_date,
        "dd_duration_days": int((trough - peak).days),
        "underwater_days": int(longest),
    }


def perf_stats(ret: pd.Series, rf: pd.Series | None = None,
               freq: int = TRADING_DAYS) -> dict:
    ret = ret.dropna()
    if rf is not None:
        rf = rf.reindex(ret.index).fillna(0)
    else:
        rf = pd.Series(0.0, index=ret.index)
    excess = ret - rf
    nav = nav_from_returns(ret)
    years = len(ret) / freq
    cagr = nav.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    vol = ret.std() * np.sqrt(freq)
    sharpe = excess.mean() / excess.std() * np.sqrt(freq) if excess.std() > 0 else np.nan
    downside = excess[excess < 0]
    sortino = (excess.mean() * freq / (downside.std() * np.sqrt(freq))) if len(downside) > 3 else np.nan
    dd = drawdown_details(nav)
    calmar = cagr / abs(dd["max_dd"]) if dd.get("max_dd", 0) < 0 else np.nan
    var95 = np.percentile(ret, 5)
    var99 = np.percentile(ret, 1)
    cvar99 = ret[ret <= var99].mean()
    return {
        "CAGR": cagr,
        "Vol": vol,
        "Sharpe": sharpe,
        "Sortino": sortino,
        "MaxDD": dd.get("max_dd", np.nan),
        "Calmar": calmar,
        "VaR95_d": -var95,
        "VaR99_d": -var99,
        "CVaR99_d": -cvar99,
        "Skew": ret.skew(),
        "Kurt": ret.kurt(),
        "HitRate": (ret > 0).mean(),
        "WorstDay": ret.min(),
        "BestDay": ret.max(),
        "N": len(ret),
    }


def monthly_return(daily_ret: pd.Series) -> pd.Series:
    return (1 + daily_ret).resample("ME").prod() - 1


def rolling_sharpe(ret: pd.Series, rf: pd.Series, window: int = 756) -> pd.Series:
    ex = ret - rf.reindex(ret.index).fillna(0)
    return (ex.rolling(window).mean() / ex.rolling(window).std()) * np.sqrt(TRADING_DAYS)


# --------------------------------------------------------------------------
# Attribution
# --------------------------------------------------------------------------
def capm(monthly_excess: pd.Series, market_excess: pd.Series) -> dict:
    mkt = market_excess.reindex(monthly_excess.index)
    df = pd.DataFrame({"y": monthly_excess.values, "x": mkt.values},
                      index=monthly_excess.index).dropna()
    if len(df) < 24:
        return {}
    y, x = df["y"], sm.add_constant(df["x"])
    res = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return {"alpha_m": res.params.iloc[0], "alpha_t": res.tvalues.iloc[0],
            "beta": res.params.iloc[1], "beta_t": res.tvalues.iloc[1],
            "r2": res.rsquared, "n": int(res.nobs)}


def ff5_alpha(monthly_excess: pd.Series, ff5: pd.DataFrame) -> dict:
    if ff5 is None:
        return {}
    ff5_m = ff5.copy()
    ff5_m.index = ff5_m.index.to_period("M").to_timestamp("M")
    X = ff5_m.reindex(monthly_excess.index)
    df = pd.DataFrame({"y": monthly_excess.values})
    for c in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]:
        df[c] = X[c].values
    df.index = monthly_excess.index
    df = df.dropna()
    if len(df) < 36:
        return {}
    y = df.iloc[:, 0]
    x = sm.add_constant(df[["Mkt-RF", "SMB", "HML", "RMW", "CMA"]])
    res = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    out = {"alpha_m": res.params["const"], "alpha_t": res.tvalues["const"],
           "r2": res.rsquared, "n": int(res.nobs)}
    for f in ["Mkt-RF", "SMB", "HML", "RMW", "CMA"]:
        out[f"beta_{f}"] = res.params[f]
        out[f"t_{f}"] = res.tvalues[f]
    return out


def summarise_table(results: dict[str, pd.Series], rf: pd.Series,
                    names: dict[str, str] | None = None) -> pd.DataFrame:
    rows = {}
    for k, v in results.items():
        s = perf_stats(v, rf)
        s["Name"] = (names or {}).get(k, k)
        rows[k] = s
    return pd.DataFrame(rows).T
