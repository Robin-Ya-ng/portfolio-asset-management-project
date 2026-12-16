"""
make_figures.py
---------------
All charts for the report and the investor deck, produced from the stored
results (../results/*.csv) so that figures can be re-generated without
re-running the backtest.

    python code/make_figures.py
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
DATA = os.path.join(ROOT, "data")
os.makedirs(FIG, exist_ok=True)

# ---------------------------------------------------------------- style --
NAVY = "#1f3b63"
RED = "#b03a2e"
GREY = "#8a8a8a"
GREEN = "#4f7942"
PURPLE = "#6b4f8a"
GOLD = "#b8860b"

plt.rcParams.update({
    "font.family": "DejaVu Serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "axes.edgecolor": "#444444",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#d9d9d9",
    "grid.linewidth": 0.6,
    "grid.alpha": 0.9,
    "legend.frameon": False,
    "legend.fontsize": 8,
    "figure.dpi": 200,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "xtick.color": "#333333",
    "ytick.color": "#333333",
})
COLORS = {"RARB": NAVY, "SPY": GREY, "60/40": RED, "Static risk parity": GREEN,
          "1/N": PURPLE}


def read(name):
    return pd.read_csv(os.path.join(RES, name), index_col=0, parse_dates=True)


# ---------------------------------------------------------------- NAV ----
def fig_nav(navs: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    order = ["RARB", "60/40", "1/N", "Static risk parity", "SPY"]
    styles = {"RARB": dict(lw=2.2, zorder=5), "SPY": dict(lw=1.0, ls="-"),
              "60/40": dict(lw=1.2), "1/N": dict(lw=1.0), "Static risk parity": dict(lw=1.2, ls="--")}
    for k in order:
        ax.plot(navs.index, navs[k], label=k, color=COLORS[k], **styles[k])
    ax.set_yscale("log")
    ax.set_yticks([1, 1.5, 2, 3, 4, 6, 8])
    ax.set_yticklabels([f"{t:g}x" for t in [1, 1.5, 2, 3, 4, 6, 8]])
    ax.yaxis.set_minor_locator(mtick.NullLocator())
    ax.set_ylim(0.55, 8.5)
    ax.set_title("Cumulative growth of $1 (log scale), Jan-2007 = 1.0")
    ax.set_ylabel("Growth of $1")
    ax.legend(loc="upper left", ncol=2)
    ax.text(0.99, 0.03, "Monthly rebalancing, 10 bp costs, unlevered",
            transform=ax.transAxes, ha="right", fontsize=7, color="#666666")
    fig.savefig(os.path.join(FIG, "fig1_nav.png"))
    plt.close(fig)


def fig_drawdown(navs: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    for k in ["RARB", "60/40", "SPY"]:
        dd = navs[k] / navs[k].cummax() - 1
        ax.plot(dd.index, dd * 100, color=COLORS[k], lw=1.6 if k == "RARB" else 1.0,
                label=f"{k} (max {dd.min()*100:.1f}%)")
    ax.fill_between(navs.index, (navs["RARB"] / navs["RARB"].cummax() - 1) * 100, 0,
                    color=NAVY, alpha=0.15)
    ax.set_title("Drawdowns from running peak")
    ax.set_ylabel("% from peak")
    ax.legend(loc="lower left", ncol=3)
    fig.savefig(os.path.join(FIG, "fig2_drawdown.png"))
    plt.close(fig)


# -------------------------------------------------------------- weights --
def fig_weights(weights: pd.DataFrame, meta: pd.DataFrame):
    cls_colors = {"Equity": "#1f3b63", "Rates": "#4e79a7", "Credit": "#a8c0d8",
                  "Commodity": "#b8860b", "FX": "#6b4f8a"}
    cls = meta.set_index("asset")["asset_class"]
    by_cls = weights.T.groupby(cls).sum().T
    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    order = [c for c in ["Equity", "Credit", "Rates", "Commodity", "FX"] if c in by_cls]
    series = [by_cls[c].values for c in order]
    ax.stackplot(by_cls.index, series, colors=[cls_colors[c] for c in order],
                 labels=order, alpha=0.95, linewidth=0)
    ax.plot(by_cls.index, by_cls.sum(axis=1), color="black", lw=1.0, label="Gross exposure")
    ax.set_title("Capital allocation by asset class (executed weights)")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.legend(ncol=6, loc="upper center", bbox_to_anchor=(0.5, -0.06),
              fontsize=7.5, handlelength=1.2)
    fig.savefig(os.path.join(FIG, "fig3_weights.png"))
    plt.close(fig)


def fig_regime(prob: pd.Series, nav_rarb: pd.Series, prices: pd.DataFrame):
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(7.0, 3.8), sharex=True,
                                  gridspec_kw={"height_ratios": [1.1, 1]})
    p = prob.dropna()
    ax.fill_between(p.index, 0, p.values, color=RED, alpha=0.55, linewidth=0)
    ax.plot(p.index, p.values, color=RED, lw=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("P(stress)")
    ax.set_title("Markov regime probability (filtered, no look-ahead)")
    ax.axhline(0.5, color="black", lw=0.6, ls=":")

    benchmark = prices["SPY"] / prices["SPY"].iloc[0]
    dd = (benchmark / benchmark.cummax() - 1) * 100
    ax2.fill_between(dd.index, dd.values, 0, color=GREY, alpha=0.35, linewidth=0)
    ax2.plot(nav_rarb.index, (nav_rarb / nav_rarb.cummax() - 1) * 100, color=NAVY, lw=1.2)
    ax2.set_ylabel("Drawdown (%)")
    ax2.set_title("S&P 500 (grey) vs RARB (navy) drawdowns", fontsize=9)
    for d0, d1 in [("2008-09-01", "2009-03-31"), ("2020-02-20", "2020-04-30"),
                   ("2022-01-01", "2022-10-31")]:
        for a in (ax, ax2):
            a.axvspan(pd.Timestamp(d0), pd.Timestamp(d1), color="#c9c9c9", alpha=0.35, lw=0)
    fig.savefig(os.path.join(FIG, "fig4_regime.png"))
    plt.close(fig)


# --------------------------------------------------------------- rolling --
def fig_rolling_sharpe(rets: pd.DataFrame, rf_daily: pd.Series):
    ex = rets[["RARB", "60/40", "SPY"]].sub(rf_daily, axis=0)
    roll = (ex.rolling(756).mean() / ex.rolling(756).std()) * np.sqrt(252)
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    for k in ["RARB", "60/40", "SPY"]:
        ax.plot(roll.index, roll[k], color=COLORS[k], lw=1.6 if k == "RARB" else 1.0, label=k)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title("Rolling 3-year Sharpe ratio")
    ax.set_ylabel("Sharpe (3y)")
    ax.legend(ncol=3, loc="lower left")
    fig.savefig(os.path.join(FIG, "fig5_rolling_sharpe.png"))
    plt.close(fig)


# ------------------------------------------------------------ attribution --
def fig_class_mix(weights: pd.DataFrame, meta: pd.DataFrame):
    cls = meta.set_index("asset")["asset_class"]
    w = weights.fillna(0)
    by_cls = w.T.groupby(cls).sum().T
    fig, ax = plt.subplots(figsize=(3.4, 2.9))
    avg = by_cls.mean().sort_values(ascending=False)
    colors = {"Equity": "#1f3b63", "Rates": "#4e79a7", "Credit": "#9db4d0",
              "Commodity": "#b8860b", "FX": "#6b4f8a"}
    wedges, _, autotexts = ax.pie(avg.values, autopct="%1.0f%%", startangle=90,
                                  colors=[colors[c] for c in avg.index],
                                  textprops={"fontsize": 8, "color": "white"})
    ax.legend(avg.index, loc="center left", bbox_to_anchor=(0.95, 0.5))
    ax.set_title("Average capital allocation\nby asset class")
    fig.savefig(os.path.join(FIG, "fig6_class_mix.png"))
    plt.close(fig)


def fig_yearly(yearly: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.0, 2.9))
    cols = ["RARB", "60/40", "SPY"]
    x = np.arange(len(yearly))
    width = 0.27
    for i, k in enumerate(cols):
        ax.bar(x + (i - 1) * width, yearly[k] * 100, width, color=COLORS[k], label=k)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([str(y) for y in yearly.index[::2]], rotation=0, fontsize=7.5)
    ax.set_ylabel("Calendar year return (%)")
    ax.set_title("Calendar-year returns")
    ax.legend(ncol=3)
    fig.savefig(os.path.join(FIG, "fig7_yearly.png"))
    plt.close(fig)


def fig_robust(rob: pd.DataFrame):
    grids = [("Trading cost (bp)", "Cost (bp)"), ("Volatility target", "Target vol"),
             ("Single-asset cap", "Single-asset cap"), ("Trend lookback (d)", "Trend lookback"),
             ("Covariance window (d)", "Covariance window"), ("Leverage cap", "Leverage cap")]
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 3.6))
    for ax, (grid, lab) in zip(axes.ravel(), grids):
        d = rob[rob.grid == grid].copy()
        d["xv"] = d["value"].astype(str)
        ax.plot(d["xv"], d["Sharpe"], marker="o", color=NAVY, lw=1.2, ms=4)
        ax.set_title(lab, fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_ylim(rob.Sharpe.min() - 0.05, rob.Sharpe.max() + 0.05)
        base = d.iloc[len(d) // 2]["Sharpe"]
        ax.axhline(base, color=GREY, lw=0.6, ls=":")
    for ax in axes[:, 0]:
        ax.set_ylabel("Sharpe ratio", fontsize=8)
    fig.suptitle("Parameter sensitivity: Sharpe ratio (dotted line = base case)",
                 fontsize=9, y=1.02, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig8_robustness.png"))
    plt.close(fig)


def fig_corr(prices: pd.DataFrame, prob: pd.Series):
    rets = prices.pct_change()
    corr = rets.rolling(63).corr()
    n = prices.shape[1]
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    avg_corr = pd.Series(index=prices.index, dtype=float)
    # pairwise correlation via covariance-implied average
    r = rets
    vol = r.rolling(63).std()
    cov = r.rolling(63, min_periods=63).cov()
    mask = np.zeros((len(prices), n, n))
    for i, j in pairs:
        mask[:, i, j] = 1
        mask[:, j, i] = 1
    cs = cov.values.reshape(len(prices), n, n)
    d = vol.values[:, :, None] * vol.values[:, None, :]
    corr_all = np.where(np.isfinite(cs) & (d > 0), cs / d, np.nan)
    avg = np.nanmean(np.where(mask > 0, corr_all, np.nan), axis=(1, 2))
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    ax.plot(prices.index, avg, color=NAVY, lw=1.2, label="Average pairwise correlation (63d)")
    ax2 = ax.twinx()
    vol_eq = rets["SPY"].rolling(63).std() * np.sqrt(252) * 100
    ax2.plot(prices.index, vol_eq, color=RED, lw=1.0, alpha=0.7, label="S&P 500 realised vol (rhs)")
    ax2.set_ylabel("S&P 500 vol (%)")
    ax.set_ylabel("Avg correlation")
    ax.set_title("Diversification regime: correlation spikes when equity vol spikes")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", bbox_to_anchor=(0.0, -0.18),
              ncol=2, fontsize=8)
    fig.savefig(os.path.join(FIG, "fig9_correlation.png"))
    plt.close(fig)


def fig_turnover(turn: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    yearly = turn["turnover"].resample("YE").sum()
    ax.bar(yearly.index.year.astype(str), yearly.values, color=NAVY, width=0.6)
    ax.set_title("Annual turnover (sum of |\u0394w|)")
    ax.set_ylabel("Turnover (x NAV)")
    ax.tick_params(axis="x", labelsize=5.5, rotation=90)
    fig.savefig(os.path.join(FIG, "fig10_turnover.png"))
    plt.close(fig)


def fig_crisis(crisis_ret: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    cols = ["RARB", "60/40", "SPY"]
    x = np.arange(len(crisis_ret))
    width = 0.25
    for i, k in enumerate(cols):
        ax.bar(x + (i - 1) * width, crisis_ret[k] * 100, width, color=COLORS[k], label=k)
    ax.set_xticks(x)
    labels = ["GFC\n2008", "COVID\n2020", "Recovery\n2020-21", "2022\nshock", "2022-26\nhiking"]
    ax.set_xticklabels([labels[i] if i < len(labels) else c for i, c in
                        enumerate(crisis_ret.index)], fontsize=7)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylabel("Total return (%)")
    ax.set_title("Behaviour in stress windows")
    ax.legend(ncol=3)
    fig.savefig(os.path.join(FIG, "fig11_crisis.png"))
    plt.close(fig)


def main():
    navs = read("navs.csv")
    rets = read("returns.csv")
    weights = read("weights.csv")
    prob = read("stress_prob.csv").iloc[:, 0]
    prices = pd.read_csv(os.path.join(DATA, "prices.csv"), index_col=0, parse_dates=True)
    meta = pd.read_csv(os.path.join(DATA, "universe.csv"))
    ff5 = pd.read_csv(os.path.join(DATA, "ff5_monthly.csv"), index_col=0, parse_dates=True)
    rf_map = {pd.Period(d, "M"): v for d, v in ff5["RF"].items()}
    rf_daily = pd.Series([rf_map.get(pd.Period(d, "M"), 0.0) / 21 for d in rets.index],
                         index=rets.index)

    fig_nav(navs)
    fig_drawdown(navs)
    fig_weights(weights, meta)
    fig_regime(prob, navs["RARB"], prices.loc[navs.index[0]:])
    fig_rolling_sharpe(rets, rf_daily)
    fig_class_mix(weights, meta)
    fig_yearly(pd.read_csv(os.path.join(RES, "yearly.csv"), index_col=0))
    fig_robust(pd.read_csv(os.path.join(RES, "robustness.csv")))
    fig_corr(prices.loc[navs.index[0]:], prob)
    fig_turnover(read("turnover.csv"))
    fig_crisis(read("crisis_returns.csv"))
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
