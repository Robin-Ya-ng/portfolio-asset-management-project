# RARB — Regime-Aware Risk Budgeting

Group project for *Portfolio and Asset Management*. A systematic multi-asset strategy that keeps the
risk-budgeting machinery of risk parity but replaces the assumption of stable risk with a measurement of
instability: a two-state Markov regime probability, a per-asset trend gate and a bounded momentum tilt feed
one constrained convex optimisation.

> **Built with:** 豆包电脑版 (Doubao desktop) and DeepSeek V4.1.

## Deliverables

| File | What it is |
| --- | --- |
| `RARB_Strategy_Report.pdf` | 10-page research report (executive summary, method, results, robustness, discussion) |
| `RARB_Pitch_Deck.pptx` | 14-slide investment-committee deck, 16:9, with speaker notes and timings (≈14 min) |
| `code/` | Modular Python implementation (data → signals → optimiser → backtest → metrics → figures → report) |
| `data/` | Cleaned price panel, log returns, Fama–French factors, universe table |
| `results/` | Every number in the report and the deck (CSV/JSON) |
| `figures/` | 11 figures at 200 dpi, used in both the report and the deck |

## Headline results (out-of-sample, 31 Jan 2007 – 20 Nov 2026, 239 monthly rebalances)

| | CAGR | Vol | Sharpe | Max DD | Calmar |
| --- | --- | --- | --- | --- | --- |
| RARB | 5.1% | 5.8% | 0.63 | −11.6% | 0.44 |
| Static risk parity | 5.1% | 6.8% | 0.54 | −17.5% | 0.29 |
| 60/40 | 7.5% | 11.6% | 0.55 | −34.2% | 0.22 |
| 1/N | 5.4% | 9.3% | 0.45 | −26.9% | 0.20 |
| S&P 500 (SPY) | 10.2% | 20.6% | 0.50 | −55.2% | 0.18 |

No leverage, 10 bp round-trip costs, 2.36x annual turnover. 2008: +3.4%; 2022: −5.5% (60/40: −16.7%).

## Code map

```
code/
├── data_pipeline.py   download + clean prices (Xueqiu forward-adjusted), build returns, FF5 factors
├── regime.py          two-state Gaussian HMM (Baum-Welch, log-space forward-backward), walk-forward
│                      filtered stress probability with causal EWMA smoothing
├── signals.py         risk-budget vectors (calm/stress), trend gate with hysteresis, momentum tilt
├── optimizer.py       risk-budgeting objective + turnover penalty + box/vol constraints (SLSQP)
├── backtest.py        monthly walk-forward engine, costs, NAV, weights, turnover
├── metrics.py         performance, drawdowns, VaR/CVaR, CAPM and FF5 attribution, crisis windows
├── run_project.py     one command: data → signals → backtest → benchmarks → variants → robustness
├── make_figures.py    all report figures (200 dpi)
├── build_report.py    injects results into report_template.html, prints PDF via headless Chrome
└── build_deck.py      builds the 14-slide pitch deck with python-pptx
```

`exp_design*.py` and `exp_smooth.py` are the parameter-search scripts kept for audit; they are not part of
the pipeline.

## Reproducing

```powershell
pip install pandas numpy scipy matplotlib statsmodels scikit-learn python-pptx openpyxl
python code\run_project.py      # ~4-6 min, reads cached raw prices in data_raw\ and rewrites results\
python code\make_figures.py     # rewrites figures\
python code\build_report.py     # rewrites RARB_Strategy_Report.pdf (needs Chrome + internet for MathJax)
python code\build_deck.py       # rewrites RARB_Pitch_Deck.pptx
```

Raw prices are cached in `data_raw\`; the cleaned panel in `data\prices.csv` can be rebuilt offline from
those files without re-downloading.

## Method summary

1. **Signal 1 — regime probability.** Two features per month (equity return scaled by long-run volatility,
   annualised realised volatility) in a two-state Gaussian HMM. Only the *filtered* probability is used,
   smoothed with a three-month half-life. Refit every 12 months on a trailing 60 months.
2. **Signal 2 — trend participation.** 100-day moving average with hysteresis (enter +1%, exit −4%), so
   risk is withdrawn quickly after a break and restored slowly.
3. **Signal 3 — momentum tilt.** 12-1 month cross-sectional z-score, bounded to [0.25, 2.0] with τ = 0.4.
4. **Optimisation.** min ½w′Σw − Σ bᵢ ln wᵢ + (λ/2)‖w − w_prev‖² s.t. 1′w = 1, 0 ≤ wᵢ ≤ c, then a
   regime-dependent volatility ceiling (8% → 5.2% target, L = 1.0, residual in T-bills) and a drawdown throttle.
5. **Costs and constraints.** 15% NAV cap per asset after water-filling, 10 bp round trip, λ = 0.02 turnover
   penalty, monthly rebalancing at the close of the next trading day.

## Caveats

- Prices are ETF total returns (dividends reinvested via the vendor's forward adjustment), so the strategy
  is a fund-proxy implementation, not a security-level sort.
- The reported Sharpe is an in-sample-of-the-research-process number: design choices were made after seeing
  the sample. Section 5 of the report (37 full re-runs) bounds the parameter sensitivity, not the analyst bias.
- Fama–French factors are monthly and lagged one month relative to the return they explain.
