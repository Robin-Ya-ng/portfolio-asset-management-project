"""
build_report.py
---------------
Renders the strategy report (HTML -> PDF) from the stored results.

    python code/build_report.py

The HTML template lives in code/report_template.html and uses $tokens so that
LaTeX braces are not confused with formatting. Numbers, tables and figures are
injected from ../results/*.csv, so the report can never disagree with the
backtest.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from string import Template

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data")
FIG = os.path.join(ROOT, "figures")

CHROME = r"C:\Program Files\Google\Chrome\Application\chrome.exe"


# ---------------------------------------------------------------- helpers --
def pct(x, d=1, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    s = f"{x*100:+.{d}f}%" if sign else f"{x*100:.{d}f}%"
    return s


def num(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def html_table(df: pd.DataFrame, index_name: str = "", highlight: str = "",
               aligns: dict | None = None, cls: str = "") -> str:
    """Booktabs-ish HTML table from a DataFrame with string-formatted cells."""
    aligns = aligns or {}
    head = "".join(
        f'<th class="{"num" if aligns.get(c) == "r" else ""}">{c}</th>' for c in df.columns)
    body = []
    for idx, row in df.iterrows():
        row_cls = ' class="total"' if idx == highlight else ""
        cells = []
        for c in df.columns:
            a = "num" if aligns.get(c) == "r" else ""
            cells.append(f'<td class="{a}">{row[c]}</td>')
        body.append(f'<tr{row_cls}><td><b>{idx}</b></td>' + "".join(cells) + "</tr>")
    return (f'<table class="{cls}"><tr><th>{index_name}</th>' + head + "</tr>"
            + "".join(body) + "</table>")


# ---------------------------------------------------------------- build -----
def main():
    perf = pd.read_csv(os.path.join(RES, "performance_table.csv"), index_col=0)
    variants = pd.read_csv(os.path.join(RES, "variants.csv"), index_col=0)
    robust = pd.read_csv(os.path.join(RES, "robustness.csv"))
    crisis = pd.read_csv(os.path.join(RES, "crisis_returns.csv"), index_col=0)
    crisis_dd = pd.read_csv(os.path.join(RES, "crisis_drawdowns.csv"), index_col=0)
    sub = pd.read_csv(os.path.join(RES, "subperiods.csv"), index_col=0)
    yearly = pd.read_csv(os.path.join(RES, "yearly.csv"), index_col=0)
    with open(os.path.join(RES, "summary.json")) as fh:
        summary = json.load(fh)
    with open(os.path.join(RES, "attribution.json")) as fh:
        attr = json.load(fh)

    prices = pd.read_csv(os.path.join(DATA, "prices.csv"), index_col=0, parse_dates=True)
    meta = pd.read_csv(os.path.join(DATA, "universe.csv"))

    # ---- universe table
    first = {a: prices[a].first_valid_index().date() for a in prices.columns}
    uni = pd.DataFrame({
        "Class": meta.set_index("asset").loc[list(prices.columns), "asset_class"],
        "Exposure": meta.set_index("asset").loc[list(prices.columns), "description"],
        "First observation": [str(first[a]) for a in prices.columns],
        "Role": ["US growth / crisis beta", "Developed ex-US equity", "Emerging equity",
                 "Real estate / inflation-linked cash flows", "Short duration: cash proxy",
                 "Intermediate duration", "Long duration: deflation hedge",
                 "Investment grade credit", "High yield: credit beta",
                 "Inflation-linked duration", "Gold: crisis and inflation hedge",
                 "Oil: supply-shock hedge", "USD: funding and risk-off hedge"],
    })
    t_universe = html_table(uni, "ETF")

    # ---- budget table
    from signals import BUDGET_CALM, BUDGET_STRESS
    b = pd.DataFrame({"Calm": BUDGET_CALM, "Stress": BUDGET_STRESS})
    b["Shift"] = b["Stress"] - b["Calm"]
    rationale = {
        "SPY": "Equity risk is the first thing to cut", "EFA": "Same, with FX add-on",
        "EEM": "Highest beta to global liquidity", "VNQ": "Rate-sensitive, correlated to equity",
        "SHY": "Liquidity buffer, low duration", "IEF": "Core hedge: receives flight-to-quality",
        "TLT": "Maximum duration: the crisis convexity", "LQD": "Spread widens, but high quality",
        "HYG": "Credit beta collapses in stress", "TIP": "Real rates fall in deflation",
        "GLD": "Non-sovereign store of value", "USO": "Demand shock destroys trend",
        "UUP": "Dollar is the funding currency in stress",
    }
    b["Rationale"] = [rationale[a] for a in b.index]
    rows = []
    for a in b.index:
        rows.append(f'<tr><td><b>{a}</b></td><td class="num">{b.loc[a,"Calm"]*100:.0f}%</td>'
                    f'<td class="num">{b.loc[a,"Stress"]*100:.0f}%</td>'
                    f'<td class="num">{b.loc[a,"Shift"]*100:+.0f} pp</td>'
                    f'<td>{b.loc[a,"Rationale"]}</td></tr>')
    t_budget = "".join(rows)

    # ---- performance table
    order = ["RARB", "Static risk parity", "60/40", "1/N", "SPY"]
    cols = ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar", "VaR99_d", "Turnover_pa"]
    labels = {"CAGR": "CAGR", "Vol": "Volatility", "Sharpe": "Sharpe", "Sortino": "Sortino",
              "MaxDD": "Max DD", "Calmar": "Calmar", "VaR99_d": "VaR 99% (1d)",
              "Turnover_pa": "Turnover p.a."}
    t_perf = pd.DataFrame(index=order, columns=[labels[c] for c in cols], dtype=object)
    for k in order:
        for c in cols:
            v = perf.loc[k, c]
            t_perf.loc[k, labels[c]] = pct(v) if c not in ("Sharpe", "Sortino", "Calmar", "Turnover_pa") \
                else (f"{v:.2f}x" if c == "Turnover_pa" else f"{v:.2f}")
    t_perf_html = html_table(t_perf, "Strategy", highlight="RARB",
                             aligns={labels[c]: "r" for c in cols})

    # ---- crisis table
    win = ["GFC 2008", "COVID crash", "Recovery 2020-2021", "2022 inflation shock"]
    cols = ["RARB", "No regime", "No trend gate", "60/40", "Static risk parity", "SPY"]
    ct = pd.DataFrame(index=win, columns=cols, dtype=object)
    for wname in win:
        for k in cols:
            ct.loc[wname, k] = f"{crisis.loc[wname,k]*100:+.1f}% ({crisis_dd.loc[wname,k]*100:.1f}%)"
    t_crisis = html_table(ct, "Window (return, max DD)", aligns={c: "r" for c in cols})

    # ---- attribution table
    rows = {}
    for k in ["RARB", "Static risk parity", "60/40"]:
        a = attr[k]["capm_spy"]
        rows[k] = {"α vs SPY (ann.)": pct(a.get("alpha_m", np.nan) * 12),
                   "t(α)": num(a.get("alpha_t", np.nan)),
                   "β vs SPY": num(a.get("beta", np.nan)), "R²": num(a.get("r2", np.nan))}
    a = attr["RARB"]["ff5"]
    rows["RARB — FF5"] = {"α vs SPY (ann.)": pct(a.get("alpha_m", np.nan) * 12),
                          "t(α)": num(a.get("alpha_t", np.nan)),
                          "β vs SPY": num(a.get("beta_Mkt-RF", np.nan)),
                          "R²": num(a.get("r2", np.nan))}
    t_attr = html_table(pd.DataFrame(rows).T, "Specification",
                        aligns={c: "r" for c in ["α vs SPY (ann.)", "t(α)", "β vs SPY", "R²"]})

    # ---- module table
    base = perf.loc["RARB"]
    mt = pd.DataFrame(index=list(variants.index) + ["RARB (base case)"],
                      columns=["CAGR", "Volatility", "Sharpe", "Max DD", "Calmar", "Δ Sharpe"],
                      dtype=object)
    for k in variants.index:
        v = variants.loc[k]
        mt.loc[k] = [pct(v["CAGR"]), pct(v["Vol"]), f"{v['Sharpe']:.2f}", pct(v["MaxDD"]),
                     f"{v['Calmar']:.2f}", f"{v['Sharpe']-base['Sharpe']:+.2f}"]
    mt.loc["RARB (base case)"] = [pct(base["CAGR"]), pct(base["Vol"]), f"{base['Sharpe']:.2f}",
                                  pct(base["MaxDD"]), f"{base['Calmar']:.2f}", "—"]
    t_modules = html_table(mt, "Specification", highlight="RARB (base case)",
                           aligns={c: "r" for c in mt.columns})

    # ---- robustness table (selected)
    sel = [("Trading cost (bp)", "20"), ("Volatility target", "0.06"),
           ("Volatility target", "0.1"), ("Single-asset cap", "0.1"),
           ("Trend lookback (d)", "200"), ("Covariance window (d)", "126"),
           ("Leverage cap", "1.5"), ("Rebalance frequency", "Q"),
           ("Regime model", "False")]
    rt = pd.DataFrame(columns=["CAGR", "Sharpe", "Max DD"], dtype=object)
    for g, v in sel:
        r = robust[(robust.grid == g) & (robust.value.astype(str) == v)].iloc[0]
        name = f"{g} = {v}"
        rt.loc[name] = [pct(r.CAGR), f"{r.Sharpe:.2f}", pct(r.MaxDD)]
    rt.loc["Base case"] = [pct(base["CAGR"]), f"{base['Sharpe']:.2f}", pct(base["MaxDD"])]
    t_robust = html_table(rt, "Specification", highlight="Base case",
                          aligns={c: "r" for c in rt.columns})

    # ---- scalars
    a_spy = attr["RARB"]["capm_spy"]; a_6040 = attr["RARB"]["capm_6040"]; a_ff5 = attr["RARB"]["ff5"]
    y22_nr = crisis.loc["2022 inflation shock", "No regime"]
    y22_nt = crisis.loc["2022 inflation shock", "No trend gate"]
    rob_sharpe = robust["Sharpe"]
    rob_ex = robust[robust.grid != "Rebalance frequency"]["Sharpe"]
    n_better = int((rob_sharpe > perf.loc["60/40", "Sharpe"]).sum())
    tokens = {
        "years_oos": f"{summary['years_oos']:.1f}",
        "cagr_rarb": pct(base["CAGR"]), "vol_rarb": pct(base["Vol"]),
        "sharpe_rarb": f"{base['Sharpe']:.2f}", "mdd_rarb": pct(base["MaxDD"]),
        "calmar_rarb": f"{base['Calmar']:.2f}",
        "cagr_6040": pct(perf.loc["60/40", "CAGR"]), "cagr_spy": pct(perf.loc["SPY", "CAGR"]),
        "vol_6040": pct(perf.loc["60/40", "Vol"]),
        "sharpe_6040": f"{perf.loc['60/40','Sharpe']:.2f}",
        "sharpe_spy": f"{perf.loc['SPY','Sharpe']:.2f}",
        "mdd_6040": pct(perf.loc["60/40", "MaxDD"]), "mdd_spy": pct(perf.loc["SPY", "MaxDD"]),
        "calmar_6040": f"{perf.loc['60/40','Calmar']:.2f}",
        "var99_rarb": pct(perf.loc["RARB", "VaR99_d"]), "var99_6040": pct(perf.loc["60/40", "VaR99_d"]),
        "var99_spy": pct(perf.loc["SPY", "VaR99_d"]),
        "beta_spy": num(a_spy["beta"]), "alpha_spy": pct(a_spy["alpha_m"] * 12),
        "alpha_t_spy": num(a_spy["alpha_t"]),
        "beta_6040": num(a_6040["beta"]), "alpha_6040": pct(a_6040["alpha_m"] * 12),
        "alpha_t_6040": num(a_6040["alpha_t"]),
        "alpha_ff5": pct(a_ff5["alpha_m"] * 12), "alpha_t_ff5": num(a_ff5["alpha_t"]),
        "hml": num(a_ff5["beta_HML"]), "hml_t": num(a_ff5["t_HML"]),
        "cma": num(a_ff5["beta_CMA"]), "cma_t": num(a_ff5["t_CMA"]),
        "gfc_rarb": pct(crisis.loc["GFC 2008", "RARB"], sign=True),
        "gfc_spy": pct(crisis.loc["GFC 2008", "SPY"], sign=True),
        "gfc_6040": pct(crisis.loc["GFC 2008", "60/40"], sign=True),
        "y22_rarb": pct(crisis.loc["2022 inflation shock", "RARB"], sign=True),
        "y22_6040": pct(crisis.loc["2022 inflation shock", "60/40"], sign=True),
        "y22_spy": pct(crisis.loc["2022 inflation shock", "SPY"], sign=True),
        "y22_srp": pct(crisis.loc["2022 inflation shock", "Static risk parity"], sign=True),
        "y22_notrend": pct(y22_nt, sign=True), "y22_noregime": pct(y22_nr, sign=True),
        "avg_gross": pct(summary["avg_gross"], 0),
        "cost_drag": pct(base["CostDrag_pa"], 2), "turnover": f"{base['Turnover_pa']:.2f}",
        "monthly_turn": pct(base["Turnover_pa"] / 12, 1),
        "rob_min": f"{rob_ex.min():.2f}", "rob_max": f"{rob_sharpe.max():.2f}",
        "rob_n": str(len(rob_sharpe)), "rob_better": str(n_better),
        "rob_median": f"{rob_sharpe.median():.2f}",
        "sharpe_cost20": f"{robust[(robust.grid=='Trading cost (bp)') & (robust.value.astype(str)=='20')].Sharpe.iloc[0]:.2f}",
        "sharpe_q": f"{robust[(robust.grid=='Rebalance frequency') & (robust.value.astype(str)=='Q')].Sharpe.iloc[0]:.2f}",
        "mdd_novol": pct(variants.loc["No volatility ceiling", "MaxDD"]),
        "table_universe": t_universe, "budget_rows": t_budget, "table_perf": t_perf_html,
        "table_crisis": t_crisis, "table_attr": t_attr, "table_modules": t_modules,
        "table_robust": t_robust,
    }

    tpl_path = os.path.join(HERE, "report_template.html")
    html = Template(open(tpl_path, encoding="utf-8").read()).substitute(tokens)
    out_html = os.path.join(ROOT, "report.html")
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("html written:", out_html)

    pdf = os.path.join(ROOT, "RARB_Strategy_Report.pdf")
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=20000",
           "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
           "file:///" + out_html.replace("\\", "/")]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    print("pdf:", pdf, os.path.exists(pdf), res.returncode)
    if res.stderr:
        print(res.stderr[-800:])


if __name__ == "__main__":
    main()
