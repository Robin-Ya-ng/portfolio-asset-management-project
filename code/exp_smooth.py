"""Quick check: effect of smoothed regime probability on base config."""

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
from regime import monthly_features, walk_forward_stress_prob
from run_project import load_data, weight_fn
from signals import hysteresis_gate, momentum_tilt


def main():
    prices, rets, ff5, rf = load_data()
    cfg = Config()
    feats = monthly_features(rets, prices, "SPY")
    gate = hysteresis_gate(prices, lookback=cfg.trend_look, enter=cfg.gate_enter, exit_=cfg.gate_exit)
    tilt = momentum_tilt(prices)
    schedule = build_schedule(prices, cfg)
    for smooth in [0.0, 1.5, 3.0, 6.0]:
        prob = walk_forward_stress_prob(feats, smooth=smooth)
        pr = run_engine(prices, rets, weight_fn(cfg, prices, rets, gate, prob, tilt),
                        rf, cfg, start=schedule[0], schedule=schedule)
        s = perf_stats(pr["ret"], rf)
        print(f"smooth={smooth:4.1f}  CAGR {s['CAGR']:.3f} Vol {s['Vol']:.3f} "
              f"Sharpe {s['Sharpe']:.3f} MaxDD {s['MaxDD']:.3f} "
              f"Turn {pr.attrs['turnover'].sum()/(len(pr)/252):.2f}")


if __name__ == "__main__":
    main()
