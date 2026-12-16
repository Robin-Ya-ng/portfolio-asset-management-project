"""Design experiment harness v4: leverage grid at cap 0.15."""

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

    rows = {}
    for lev in [1.0, 1.1, 1.2, 1.3]:
        for tv in [0.07, 0.08]:
            kw = dict(nav_cap=0.15, target_vol=tv, lev_cap=lev,
                      gate_mode="binary", tilt_tau=0.4)
            cfg = Config(**kw)
            pr = run_engine(prices, rets, rarb_weight_fn(cfg, prices, rets, gate_b, prob, tilt),
                            rf, cfg, start=schedule[0], schedule=schedule)
            s = perf_stats(pr["ret"], rf)
            s["Turnover"] = pr.attrs["turnover"].sum() / (len(pr) / 252)
            s["Gross"] = pr["gross"].mean()
            rows[f"lev{lev}_tv{tv}"] = s
    tbl = pd.DataFrame(rows).T
    print(tbl[["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar", "Gross", "Turnover"]].round(3).to_string())


if __name__ == "__main__":
    main()
