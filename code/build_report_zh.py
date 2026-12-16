"""
build_report_zh.py
-------------------
Renders the Chinese version of the strategy report (HTML -> PDF).

    python code/build_report_zh.py

Same numbers, same figures, same token system as build_report.py; the Chinese
template lives in code/report_template_zh.html and the table labels are
translated here. Output: report_zh.html -> RARB_Strategy_Report_CN.pdf.
"""

from __future__ import annotations

import json
import os
import subprocess
from string import Template

import numpy as np
import pandas as pd

from build_report import CHROME, DATA, FIG, HERE, RES, ROOT, html_table, num, pct

CLASS_ZH = {"Equity": "股票", "Rates": "利率", "Credit": "信用",
            "Commodity": "商品", "FX": "外汇"}
EXPO_ZH = {
    "US large-cap equity": "美股大盘",
    "Developed ex-US equity": "发达市场（除美国）",
    "Emerging market equity": "新兴市场股票",
    "US REITs": "美国 REITs",
    "US Treasury 1-3y": "美国国债 1–3 年",
    "US Treasury 7-10y": "美国国债 7–10 年",
    "US Treasury 20y+": "美国国债 20 年以上",
    "US investment grade credit": "美国投资级信用",
    "US high yield credit": "美国高收益信用",
    "US TIPS": "美国通胀保值债（TIPS）",
    "Gold": "黄金",
    "Crude oil": "原油",
    "US dollar index": "美元指数",
}
ROLE_ZH = [
    "美股增长 / 危机 beta", "发达市场（除美国）股票", "新兴市场股票",
    "地产 / 通胀挂钩现金流", "短久期：现金代理", "中期久期",
    "长久期：通缩对冲", "投资级信用", "高收益：信用 beta",
    "通胀挂钩久期", "黄金：危机与通胀对冲", "原油：供给冲击对冲",
    "美元：融资与避险对冲",
]
BUDGET_WHY = {
    "SPY": "先砍股票风险", "EFA": "同上，外加汇率敞口",
    "EEM": "对全球流动性 beta 最高", "VNQ": "对利率敏感，与股票同向",
    "SHY": "流动性缓冲，短久期", "IEF": "核心对冲：避险资金流入",
    "TLT": "最大久期：危机凸性", "LQD": "利差走阔，但资质较高",
    "HYG": "信用 beta 在压力中崩塌", "TIP": "通缩下实际利率下行",
    "GLD": "非主权价值储藏", "USO": "需求冲击破坏趋势",
    "UUP": "美元是压力期的融资货币",
}
PERF_LABELS = {"CAGR": "年化收益", "Vol": "年化波动", "Sharpe": "夏普",
               "Sortino": "索提诺", "MaxDD": "最大回撤", "Calmar": "卡玛",
               "VaR99_d": "日 VaR 99%", "Turnover_pa": "年换手"}
PERF_ROWS = {"RARB": "RARB", "Static risk parity": "静态风险平价", "60/40": "60/40",
             "1/N": "等权 1/N", "SPY": "标普 500（SPY）"}
CRISIS_WIN = {"GFC 2008": "2008 金融危机", "COVID crash": "2020 疫情冲击",
              "Recovery 2020-2021": "2020–21 复苏",
              "2022 inflation shock": "2022 通胀冲击"}
CRISIS_COLS = {"RARB": "RARB", "No regime": "无状态模型", "No trend gate": "无趋势闸门",
               "60/40": "60/40", "Static risk parity": "静态风险平价", "SPY": "标普 500"}
MODULE_ZH = {"No regime": "无状态模型", "No trend gate": "无趋势闸门",
             "No momentum tilt": "无动量倾斜", "No drawdown control": "无回撤控制",
             "No volatility ceiling": "无波动率上限"}
ROBUST_ZH = {
    "Trading cost (bp)": "交易成本（bp）", "Volatility target": "目标波动率",
    "Single-asset cap": "单资产上限", "Trend lookback (d)": "趋势回看（天）",
    "Covariance window (d)": "协方差窗口（天）", "Leverage cap": "杠杆上限",
    "Rebalance frequency": "再平衡频率", "Regime model": "状态模型",
}
ROBUST_VAL = {"Q": "季度", "False": "关闭"}


def main():
    perf = pd.read_csv(os.path.join(RES, "performance_table.csv"), index_col=0)
    variants = pd.read_csv(os.path.join(RES, "variants.csv"), index_col=0)
    robust = pd.read_csv(os.path.join(RES, "robustness.csv"))
    crisis = pd.read_csv(os.path.join(RES, "crisis_returns.csv"), index_col=0)
    crisis_dd = pd.read_csv(os.path.join(RES, "crisis_drawdowns.csv"), index_col=0)
    with open(os.path.join(RES, "summary.json")) as fh:
        summary = json.load(fh)
    with open(os.path.join(RES, "attribution.json")) as fh:
        attr = json.load(fh)

    prices = pd.read_csv(os.path.join(DATA, "prices.csv"), index_col=0, parse_dates=True)
    meta = pd.read_csv(os.path.join(DATA, "universe.csv")).set_index("asset")

    # ---- universe table
    first = {a: prices[a].first_valid_index().date() for a in prices.columns}
    uni = pd.DataFrame({
        "类别": [CLASS_ZH[meta.loc[a, "asset_class"]] for a in prices.columns],
        "暴露": [EXPO_ZH.get(meta.loc[a, "description"], meta.loc[a, "description"])
                 for a in prices.columns],
        "首个观测日": [str(first[a]) for a in prices.columns],
        "组合中的角色": ROLE_ZH,
    }, index=list(prices.columns))
    t_universe = html_table(uni, "ETF")

    # ---- budget table
    from signals import BUDGET_CALM, BUDGET_STRESS
    rows = []
    for a in BUDGET_CALM.index if hasattr(BUDGET_CALM, "index") else list(BUDGET_CALM):
        c, s = BUDGET_CALM[a] * 100, BUDGET_STRESS[a] * 100
        rows.append(
            f'<tr><td><b>{a}</b></td><td class="num">{c:.0f}%</td>'
            f'<td class="num">{s:.0f}%</td>'
            f'<td class="num">{s - c:+.0f} pp</td>'
            f'<td>{BUDGET_WHY[a]}</td></tr>')
    t_budget = "".join(rows)

    # ---- performance table
    order = ["RARB", "Static risk parity", "60/40", "1/N", "SPY"]
    cols = ["CAGR", "Vol", "Sharpe", "Sortino", "MaxDD", "Calmar", "VaR99_d", "Turnover_pa"]
    t_perf = pd.DataFrame(index=[PERF_ROWS[k] for k in order],
                          columns=[PERF_LABELS[c] for c in cols], dtype=object)
    for k in order:
        for c in cols:
            v = perf.loc[k, c]
            t_perf.loc[PERF_ROWS[k], PERF_LABELS[c]] = (
                pct(v) if c not in ("Sharpe", "Sortino", "Calmar", "Turnover_pa")
                else (f"{v:.2f}x" if c == "Turnover_pa" else f"{v:.2f}"))
    t_perf_html = html_table(t_perf, "策略", highlight="RARB",
                             aligns={PERF_LABELS[c]: "r" for c in cols})

    # ---- crisis table
    win = list(CRISIS_WIN)
    ccols = list(CRISIS_COLS)
    ct = pd.DataFrame(index=[CRISIS_WIN[w] for w in win],
                      columns=[CRISIS_COLS[c] for c in ccols], dtype=object)
    for wname in win:
        for k in ccols:
            ct.loc[CRISIS_WIN[wname], CRISIS_COLS[k]] = (
                f"{crisis.loc[wname, k]*100:+.1f}% ({crisis_dd.loc[wname, k]*100:.1f}%)")
    t_crisis = html_table(ct, "窗口（收益，期内最大回撤）",
                          aligns={CRISIS_COLS[c]: "r" for c in ccols})

    # ---- attribution table
    rows = {}
    for k in ["RARB", "Static risk parity", "60/40"]:
        a = attr[k]["capm_spy"]
        rows[PERF_ROWS[k]] = {"年化 α（对 SPY）": pct(a.get("alpha_m", np.nan) * 12),
                              "t(α)": num(a.get("alpha_t", np.nan)),
                              "β（对 SPY）": num(a.get("beta", np.nan)),
                              "R²": num(a.get("r2", np.nan))}
    a = attr["RARB"]["ff5"]
    rows["RARB — 五因子"] = {"年化 α（对 SPY）": pct(a.get("alpha_m", np.nan) * 12),
                             "t(α)": num(a.get("alpha_t", np.nan)),
                             "β（对 SPY）": num(a.get("beta_Mkt-RF", np.nan)),
                             "R²": num(a.get("r2", np.nan))}
    t_attr = html_table(pd.DataFrame(rows).T, "设定",
                        aligns={c: "r" for c in ["年化 α（对 SPY）", "t(α)", "β（对 SPY）", "R²"]})

    # ---- module table
    base = perf.loc["RARB"]
    mt = pd.DataFrame(index=[MODULE_ZH[k] for k in variants.index] + ["RARB（基准设定）"],
                      columns=["年化收益", "年化波动", "夏普", "最大回撤", "卡玛", "Δ 夏普"],
                      dtype=object)
    for k in variants.index:
        v = variants.loc[k]
        mt.loc[MODULE_ZH[k]] = [pct(v["CAGR"]), pct(v["Vol"]), f"{v['Sharpe']:.2f}",
                                pct(v["MaxDD"]), f"{v['Calmar']:.2f}",
                                f"{v['Sharpe']-base['Sharpe']:+.2f}"]
    mt.loc["RARB（基准设定）"] = [pct(base["CAGR"]), pct(base["Vol"]), f"{base['Sharpe']:.2f}",
                              pct(base["MaxDD"]), f"{base['Calmar']:.2f}", "—"]
    t_modules = html_table(mt, "设定", highlight="RARB（基准设定）",
                           aligns={c: "r" for c in mt.columns})

    # ---- robustness table (selected)
    sel = [("Trading cost (bp)", "20"), ("Volatility target", "0.06"),
           ("Volatility target", "0.1"), ("Single-asset cap", "0.1"),
           ("Trend lookback (d)", "200"), ("Covariance window (d)", "126"),
           ("Leverage cap", "1.5"), ("Rebalance frequency", "Q"),
           ("Regime model", "False")]
    rt = pd.DataFrame(columns=["年化收益", "夏普", "最大回撤"], dtype=object)
    for g, v in sel:
        r = robust[(robust.grid == g) & (robust.value.astype(str) == v)].iloc[0]
        name = f"{ROBUST_ZH.get(g, g)} = {ROBUST_VAL.get(v, v)}"
        rt.loc[name] = [pct(r.CAGR), f"{r.Sharpe:.2f}", pct(r.MaxDD)]
    rt.loc["基准设定"] = [pct(base["CAGR"]), f"{base['Sharpe']:.2f}", pct(base["MaxDD"])]
    t_robust = html_table(rt, "设定", highlight="基准设定",
                          aligns={c: "r" for c in rt.columns})

    # ---- scalars
    a_spy = attr["RARB"]["capm_spy"]
    a_6040 = attr["RARB"]["capm_6040"]
    a_ff5 = attr["RARB"]["ff5"]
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
        "var99_rarb": pct(perf.loc["RARB", "VaR99_d"]),
        "var99_6040": pct(perf.loc["60/40", "VaR99_d"]),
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
        "y22_notrend": pct(y22_nt, sign=True),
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

    tpl_path = os.path.join(HERE, "report_template_zh.html")
    html = Template(open(tpl_path, encoding="utf-8").read()).substitute(tokens)
    out_html = os.path.join(ROOT, "report_zh.html")
    with open(out_html, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("html written:", out_html)

    pdf = os.path.join(ROOT, "RARB_Strategy_Report_CN.pdf")
    cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox",
           "--run-all-compositor-stages-before-draw", "--virtual-time-budget=20000",
           "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
           "file:///" + out_html.replace("\\", "/")]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    print("pdf:", pdf, os.path.exists(pdf), res.returncode)
    if res.returncode != 0 and res.stderr:
        print(res.stderr[-800:])


if __name__ == "__main__":
    main()
