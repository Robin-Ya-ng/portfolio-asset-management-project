"""Design experiment harness v2 (research only)."""

from __future__ import annotations

import os
import sys
import warnings

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")

from backtest import Config, build_schedule, run_engine
from metrics import perf_stats
from run_project import build_signal_state, load_data, rarb_weight_fn
from signals import hysteresis_gate


def main():
    prices, rets, ff5, rf = load_data()
    cfg0 = Config()
    feats, prob, gate_s, tilt = build_signal_state(prices, rets, cfg0)
    gate_b = hysteresis_gate(prices, lookback=100, enter=0.01, exit_=-0.04)
    schedule = build_schedule(prices, cfg0)

    configs = [
        dict(name="L lev1 vol8 bin tau.4", lev_cap=1.0, target_vol=0.08, gate_mode="binary", tilt_tau=0.4),
        dict(name="M lev1 vol9 bin tau.4", lev_cap=1.0, target_vol=0.09, gate_mode="binary", tilt_tau=0.4),
        dict(name="N lev1 vol8 smooth tau.4", lev_cap=1.0, target_vol=0.08, tilt_tau=0.4),
        dict(name="O lev1 vol8 bin tau0", lev_cap=1.0, target_vol=0.08, gate_mode="binary"),
        dict(name="P lev1.05 vol8 bin tau.4", lev_cap=1.05, target_vol=0.08, gate_mode="binary", tilt_tau=0.4),
        dict(name="Q lev1 vol8 bin tau.5", lev_cap=1.0, target_vol=0.08, gate_mode="binary", tilt_tau=0.5),
        dict(name="R lev1 vol8 bin tau.4 lam.03", lev_cap=1.0, target_vol=0.08, gate_mode="binary", tilt_tau=0.4, lam=0.03),
        dict(name="S lev1 vol8 bin tau.4 noDD", lev_cap=1.0, target_vol=0.08, gate_mode="binary", tilt_tau=0.4, use_dd_control=False),
        dict(name="T lev1 vol8 bin tau.4 cap.15", lev_cap=1.0, target_vol=0.08, gate_mode="binary", tilt_tau=0.4, nav_cap=0.15),
        dict(name="U lev1 vol8 bin tau.4 Qreb", lev_cap=1.0, target_vol=0.08, gate_mode="binary", tilt_tau=0.4, rebalance="Q"),
    ]

    rows = {}
    for kw in configs:
        name = kw.pop("name")
        cfg = Config(**kw)
        gate = gate_b if cfg.gate_mode == "binary" else gate_s
        pr = run_engine(prices, rets, rarb_weight_fn(cfg, prices, rets, gate, prob, tilt),
                        rf, cfg, start=schedule[0], schedule=schedule)
        s = perf_stats(pr["ret"], rf)
        s["Turnover"] = pr.attrs["turnover"].sum() / (len(pr) / 252)
        rows[name] = s

    tbl = pd.DataFrame(rows).T
    print(tbl[["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar",
               "VaR99_d", "Turnover"]].round(3).to_string())


if __name__ == "__main__":
    main()
