"""Design experiment harness (research only, not part of the deliverable).

Runs a small grid of economically motivated design choices and prints the
key statistics so that the base-case configuration can be chosen for
economic reasons rather than by data mining.
"""

from __future__ import annotations

import os
import sys
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from backtest import Config, build_schedule, compute_target_weights, run_engine
from metrics import perf_stats
from run_project import build_signal_state, load_data, rarb_weight_fn


def run(cfg, prices, rets, rf, feats, prob, gate_s, gate_b, tilt, schedule):
    gate = gate_b if cfg.gate_mode == "binary" else gate_s
    pr = run_engine(prices, rets, rarb_weight_fn(cfg, prices, rets, gate, prob, tilt),
                    rf, cfg, start=schedule[0], schedule=schedule)
    s = perf_stats(pr["ret"], rf)
    turn = pr.attrs["turnover"].sum() / (len(pr) / 252)
    s["Turnover"] = turn
    s["Name"] = cfg.extra.get("name", "")
    return s, pr


def main():
    prices, rets, ff5, rf = load_data()
    cfg0 = Config()
    feats, prob, gate_s, tilt = build_signal_state(prices, rets, cfg0)
    from signals import hysteresis_gate
    gate_b = hysteresis_gate(prices, lookback=100, enter=0.01, exit_=-0.04)
    schedule = build_schedule(prices, cfg0)

    configs = [
        dict(name="A base smooth200 tau0 vol7", ),
        dict(name="B binary100 tau0 vol7", gate_mode="binary"),
        dict(name="C smooth tau0.4", tilt_tau=0.4),
        dict(name="D binary100 tau0.4", gate_mode="binary", tilt_tau=0.4),
        dict(name="E smooth tau0.6", tilt_tau=0.6),
        dict(name="F binary tau0.4 vol8", gate_mode="binary", tilt_tau=0.4, target_vol=0.08),
        dict(name="G smooth tau0.4 vol8", tilt_tau=0.4, target_vol=0.08),
        dict(name="H smooth tau0.4 vol9", tilt_tau=0.4, target_vol=0.09),
        dict(name="I binary tau0.4 lam0", gate_mode="binary", tilt_tau=0.4, lam=0.0),
        dict(name="J binary tau0.4 cap0.10", gate_mode="binary", tilt_tau=0.4, nav_cap=0.10),
        dict(name="K binary tau0.4 lev1.0", gate_mode="binary", tilt_tau=0.4, lev_cap=1.0),
    ]

    rows = {}
    for kw in configs:
        name = kw.pop("name")
        cfg = Config(**kw)
        cfg.extra["name"] = name
        s, pr = run(cfg, prices, rets, rf, feats, prob, gate_s, gate_b, tilt, schedule)
        rows[name] = s

    tbl = pd.DataFrame(rows).T
    print(tbl[["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar",
               "VaR99_d", "Turnover"]].round(3).to_string())


if __name__ == "__main__":
    main()
