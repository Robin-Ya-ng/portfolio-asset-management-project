"""
run_project.py
--------------
Master script for the Regime-Aware Risk Budgeting (RARB) strategy.

    python code/run_project.py

Produces everything the report and the deck need:
    ../results/performance_table.csv      strategy vs benchmarks
    ../results/variants.csv               module attribution
    ../results/robustness.csv             single-parameter sensitivity
    ../results/subperiods.csv             crisis / cycle behaviour
    ../results/yearly.csv                 calendar-year returns
    ../results/navs.csv, returns.csv      daily series
    ../results/weights.csv                executed weights
    ../results/stress_prob.csv            regime probabilities
    ../results/attribution.json           CAPM / Fama-French five factor
    ../results/summary.json               scalars used in the text
"""

from __future__ import annotations

import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from backtest import Config, build_schedule, compute_target_weights, run_engine
from metrics import (capm, ff5_alpha, monthly_return, perf_stats, rolling_sharpe,
                     summarise_table)
from regime import monthly_features, walk_forward_stress_prob
from signals import hysteresis_gate, momentum_tilt, trend_gate

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")
os.makedirs(RES, exist_ok=True)


# --------------------------------------------------------------------------
# Data and signal state
# --------------------------------------------------------------------------
def load_data():
    prices = pd.read_csv(os.path.join(DATA, "prices.csv"), index_col=0, parse_dates=True)
    prices = prices.sort_index().ffill(limit=3)
    rets = prices.pct_change()
    ff5 = pd.read_csv(os.path.join(DATA, "ff5_monthly.csv"), index_col=0, parse_dates=True)
    rf_map = {pd.Period(d, "M"): v for d, v in ff5["RF"].items()}
    rf_daily = pd.Series([rf_map.get(pd.Period(d, "M"), 0.0) / 21 for d in prices.index],
                         index=prices.index)
    return prices, rets, ff5, rf_daily


def signal_state(prices, rets, cfg: Config, gates: dict | None = None):
    feats = monthly_features(rets, prices, "SPY")
    prob = walk_forward_stress_prob(feats, refit_every=cfg.regime_refit,
                                    window=cfg.regime_window, min_window=cfg.regime_min)
    gates = gates or {}
    if cfg.trend_look not in gates:
        gates[cfg.trend_look] = (
            trend_gate(prices, lookback=cfg.trend_look, width=cfg.trend_width),
            hysteresis_gate(prices, lookback=cfg.trend_look,
                            enter=cfg.gate_enter, exit_=cfg.gate_exit),
        )
    gate_s, gate_b = gates[cfg.trend_look]
    gate = gate_b if cfg.gate_mode == "binary" else gate_s
    tilt = momentum_tilt(prices)
    return feats, prob, gate, tilt


def weight_fn(cfg, prices, rets, gate, prob, tilt):
    def fn(date, prev_w, dd):
        return compute_target_weights(date, prices, rets, gate, prob, cfg,
                                      prev_w=prev_w, dd=dd, tilt=tilt)
    return fn


def static_fn(weights: dict, assets: list[str]):
    def fn(date, prev_w, dd):
        out = np.zeros(len(assets))
        for k, v in weights.items():
            if k in assets:
                out[assets.index(k)] = v
        return out
    return fn


def run_one(cfg, prices, rets, rf, gate, prob, tilt, schedule=None):
    sch = schedule if schedule is not None else build_schedule(prices, cfg)
    return run_engine(prices, rets, weight_fn(cfg, prices, rets, gate, prob, tilt),
                      rf, cfg, start=sch[0], schedule=sch)


# ------------------------------------------------------------------
def main():
    prices, rets, ff5, rf = load_data()
    assets = list(prices.columns)
    base = Config()
    feats, prob, gate, tilt = signal_state(prices, rets, base)
    schedule = build_schedule(prices, base)
    print(f"panel {prices.index[0].date()} -> {prices.index[-1].date()}, {prices.shape[1]} assets")
    print(f"OOS {schedule[0].date()} -> {prices.index[-1].date()} ({len(schedule)} monthly rebalances)")

    rarb = run_one(base, prices, rets, rf, gate, prob, tilt, schedule)

    # benchmarks -----------------------------------------------------------
    spy = run_engine(prices, rets, static_fn({"SPY": 1.0}, assets), rf, base,
                     start=schedule[0], schedule=schedule)
    sixty = run_engine(prices, rets, static_fn({"SPY": 0.6, "IEF": 0.4}, assets), rf,
                       base, start=schedule[0], schedule=schedule)
    ew = run_engine(prices, rets, static_fn({a: 1 / len(assets) for a in assets}, assets),
                    rf, base, start=schedule[0], schedule=schedule)
    srp_cfg = Config(use_regime=False, use_trend=False, tilt_tau=0.0, lam=0.0,
                     use_dd_control=False)
    srp = run_one(srp_cfg, prices, rets, rf, gate, prob, tilt, schedule)

    # module attribution ---------------------------------------------------
    variant_cfgs = {
        "No regime": dict(use_regime=False),
        "No trend gate": dict(use_trend=False),
        "No momentum tilt": dict(tilt_tau=0.0),
        "No drawdown control": dict(use_dd_control=False),
        "No volatility ceiling": dict(use_vol_target=False),
        "Static risk parity": dict(use_regime=False, use_trend=False, tilt_tau=0.0, lam=0.0,
                                   use_dd_control=False),
    }
    variants = {}
    for name, kw in variant_cfgs.items():
        cfg = Config(**{**base.__dict__, **kw})
        variants[name] = run_one(cfg, prices, rets, rf, gate, prob, tilt, schedule)

    strategies = {"RARB": rarb, "SPY": spy, "60/40": sixty, "1/N": ew,
                  "Static risk parity": srp}
    strategies.update(variants)
    rets_all = {k: v["ret"] for k, v in strategies.items()}

    table = summarise_table({k: v for k, v in rets_all.items()
                             if k in ["RARB", "SPY", "60/40", "1/N", "Static risk parity"]}, rf)
    for nm in table.index:
        obj = strategies[nm]
        table.loc[nm, "Turnover_pa"] = obj.attrs["turnover"].sum() / (len(obj) / 252)
        table.loc[nm, "CostDrag_pa"] = obj.attrs["costs"].sum() / (len(obj) / 252)
        table.loc[nm, "AvgGross"] = obj["gross"].mean()

    vtable = summarise_table({k: v for k, v in rets_all.items() if k not in table.index}, rf)
    for nm in vtable.index:
        vtable.loc[nm, "Turnover_pa"] = strategies[nm].attrs["turnover"].sum() / (len(strategies[nm]) / 252)

    # robustness -----------------------------------------------------------
    grids = {
        "Trading cost (bp)": ("cost_bps", [0, 5, 10, 20]),
        "Volatility target": ("target_vol", [0.05, 0.06, 0.07, 0.08, 0.10]),
        "Single-asset cap": ("nav_cap", [0.10, 0.15, 0.20]),
        "Trend lookback (d)": ("trend_look", [60, 100, 150, 200]),
        "Momentum tilt": ("tilt_tau", [0.0, 0.20, 0.40, 0.60]),
        "Turnover penalty": ("lam", [0.0, 0.02, 0.05, 0.10]),
        "Covariance window (d)": ("cov_window", [126, 252, 504]),
        "Stress vol cut": ("vol_target_kappa", [0.0, 0.35, 0.60]),
        "Leverage cap": ("lev_cap", [1.0, 1.2, 1.5]),
        "Rebalance frequency": ("rebalance", ["M", "Q"]),
        "Regime model": ("use_regime", [False, True]),
    }
    rob_rows = []
    gates: dict[int, tuple] = {}
    for gname, (attr, values) in grids.items():
        for v in values:
            cfg = Config(**{**base.__dict__, **{attr: v}})
            g = gate
            if attr == "trend_look":
                if v not in gates:
                    gates[v] = (trend_gate(prices, lookback=v, width=cfg.trend_width),
                                hysteresis_gate(prices, lookback=v,
                                                enter=cfg.gate_enter, exit_=cfg.gate_exit))
                g = gates[v][1] if cfg.gate_mode == "binary" else gates[v][0]
            sch = build_schedule(prices, cfg) if attr == "rebalance" else schedule
            pr = run_engine(prices, rets, weight_fn(cfg, prices, rets, g, prob, tilt),
                            rf, cfg, start=sch[0], schedule=sch)
            s = perf_stats(pr["ret"], rf)
            s.update({"grid": gname, "param": attr, "value": str(v),
                      "Turnover_pa": pr.attrs["turnover"].sum() / (len(pr) / 252)})
            rob_rows.append(s)
            print(f"  {gname:24s} {v!s:>6s} Sharpe {s['Sharpe']:.3f}  CAGR {s['CAGR']:.3f}  DD {s['MaxDD']:.3f}")
    robustness = pd.DataFrame(rob_rows)

    # crisis behaviour -----------------------------------------------------
    crisis_windows = {
        "GFC 2008": ("2008-01-01", "2009-02-28"),
        "COVID crash": ("2020-02-15", "2020-04-30"),
        "Recovery 2020-2021": ("2020-05-01", "2021-12-31"),
        "2022 inflation shock": ("2022-01-01", "2022-12-31"),
        "2022-2026 hiking cycle": ("2022-01-01", "2026-12-31"),
    }
    crisis_ret = {}
    crisis_dd = {}
    for wname, (a, b) in crisis_windows.items():
        row_r, row_d = {}, {}
        for nm in ["RARB", "No regime", "No trend gate", "60/40", "SPY", "Static risk parity"]:
            r = rets_all[nm].loc[a:b]
            if len(r) < 20:
                continue
            nav = (1 + r).cumprod()
            row_r[nm] = float(nav.iloc[-1] - 1)
            row_d[nm] = float((nav / nav.cummax() - 1).min())
        crisis_ret[wname] = row_r
        crisis_dd[wname] = row_d
    crisis = pd.DataFrame(crisis_ret).T
    crisis_dd = pd.DataFrame(crisis_dd).T
    crisis.to_csv(os.path.join(RES, "crisis_returns.csv"))
    crisis_dd.to_csv(os.path.join(RES, "crisis_drawdowns.csv"))

    # sub-periods ----------------------------------------------------------
    periods = {
        "GFC 2007-2009": ("2007-01-01", "2009-12-31"),
        "Post-GFC 2010-2019": ("2010-01-01", "2019-12-31"),
        "COVID 2020-2021": ("2020-01-01", "2021-12-31"),
        "Inflation 2022-2026": ("2022-01-01", "2026-12-31"),
        "Full sample": ("2007-01-01", "2026-12-31"),
    }
    sub = {}
    for pname, (a, b) in periods.items():
        for nm in ["RARB", "SPY", "60/40", "1/N", "Static risk parity"]:
            r = rets_all[nm].loc[a:b]
            s = perf_stats(r, rf.loc[a:b])
            s["Name"], s["Period"] = nm, pname
            sub[f"{pname}|{nm}"] = s
    subperiods = pd.DataFrame(sub).T

    # yearly ---------------------------------------------------------------
    yearly = (1 + pd.DataFrame({k: rets_all[k] for k in ["RARB", "SPY", "60/40", "1/N"]})
              ).groupby(rets_all["RARB"].index.year).prod() - 1
    yearly.index.name = "Year"

    # attribution ----------------------------------------------------------
    m_rf = rf.resample("ME").sum()
    attr = {}
    for nm in ["RARB", "SPY", "60/40", "Static risk parity"]:
        m = monthly_return(rets_all[nm])
        ex = (m - m_rf.reindex(m.index).fillna(0)).dropna()
        market = (monthly_return(rets_all["SPY"]) - m_rf.reindex(m.index).fillna(0)).dropna()
        bm6040 = (monthly_return(rets_all["60/40"]) - m_rf.reindex(m.index).fillna(0)).dropna()
        attr[nm] = {"capm_spy": capm(ex, market), "capm_6040": capm(ex, bm6040),
                    "ff5": ff5_alpha(ex, ff5)}

    # diagnostics ----------------------------------------------------------
    w = rarb.attrs["weights"]
    w = w[w.sum(axis=1) > 0]
    avg_w = w.mean()
    meta = pd.read_csv(os.path.join(DATA, "universe.csv"))
    cls = dict(zip(meta.asset, meta.asset_class))
    class_w = avg_w.groupby(pd.Series(cls)).sum()
    stress_days = float((prob.dropna() > 0.5).mean())
    vac = (1 + rarb["ret"]).resample("ME").prod() - 1
    dw = rarb["drawdown"]
    summary = {
        "n_assets": int(prices.shape[1]),
        "start": str(prices.index[0].date()), "end": str(prices.index[-1].date()),
        "oos_start": str(schedule[0].date()),
        "n_obs": int(len(prices)),
        "n_rebalances": int(len(schedule)),
        "years_oos": round(len(rarb) / 252, 2),
        "p_stress_share": round(stress_days, 3),
        "avg_gross": round(float(rarb["gross"].mean()), 3),
        "avg_weights": {a: round(float(avg_w.get(a, 0)), 4) for a in assets},
        "avg_class_weights": {k: round(float(v), 4) for k, v in class_w.items()},
        "stats": {k: {kk: (None if (isinstance(vv, float) and not np.isfinite(vv)) else float(vv))
                      for kk, vv in table.loc[k].items() if kk != "Name"}
                  for k in table.index},
        "correlation_to_spy": round(float(rets_all["RARB"].corr(rets_all["SPY"] * 1)), 3),
        "beta_to_spy": round(float(rets_all["RARB"].cov(rets_all["SPY"]) / rets_all["SPY"].var()), 3),
    }

    # save -------------------------------------------------------------------
    table.to_csv(os.path.join(RES, "performance_table.csv"))
    vtable.to_csv(os.path.join(RES, "variants.csv"))
    robustness.to_csv(os.path.join(RES, "robustness.csv"), index=False)
    subperiods.to_csv(os.path.join(RES, "subperiods.csv"))
    yearly.to_csv(os.path.join(RES, "yearly.csv"))
    pd.DataFrame({k: v["nav"] for k, v in strategies.items()}).to_csv(os.path.join(RES, "navs.csv"))
    pd.DataFrame({k: v["ret"] for k, v in strategies.items()}).to_csv(os.path.join(RES, "returns.csv"))
    w.to_csv(os.path.join(RES, "weights.csv"))
    prob.to_csv(os.path.join(RES, "stress_prob.csv"))
    pd.DataFrame({"turnover": rarb.attrs["turnover"], "cost": rarb.attrs["costs"]}).to_csv(
        os.path.join(RES, "turnover.csv"))
    with open(os.path.join(RES, "attribution.json"), "w") as fh:
        json.dump(attr, fh, indent=2, default=float)
    with open(os.path.join(RES, "summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=float)

    cols = ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar", "VaR99_d",
            "Turnover_pa", "CostDrag_pa", "AvgGross"]
    print("\nPerformance\n", table[cols].astype(float).round(3).to_string())
    print("\nModules\n", vtable[["CAGR", "Vol", "Sharpe", "MaxDD", "Calmar"]].astype(float).round(3).to_string())
    print("\nSub-periods (RARB vs SPY)\n",
          subperiods.loc[[i for i in subperiods.index if "RARB" in i or "SPY" in i],
                         ["CAGR", "Vol", "MaxDD", "Sharpe"]].astype(float).round(3).to_string())
    return dict(locals())


if __name__ == "__main__":
    main()
