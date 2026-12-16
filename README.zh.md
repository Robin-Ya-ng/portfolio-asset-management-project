# RARB —— 状态感知的风险预算（Regime-Aware Risk Budgeting）

*投资组合与资产管理* 课程小组项目。这是一套系统化的多资产策略：保留风险平价的风险预算机械结构，但把“风险稳定”的假设替换为“对不稳定的度量”——用两状态马尔可夫模型给出的状态概率、逐资产趋势闸门与有界动量倾斜，驱动一个带约束的凸优化问题。

> **完成方式：** 本项目通过豆包电脑版与 DeepSeek V4.1 完成。

## 交付物

| 文件 | 内容 |
| --- | --- |
| `RARB_Strategy_Report_CN.pdf` | 中文研究报告，10 页 A4（执行摘要、方法论、实证结果、稳健性检验、讨论） |
| `RARB_Strategy_Report.pdf` | 英文研究报告，10 页 A4（同一套数字与图表） |
| `RARB_Pitch_Deck.pptx` | 投资委员会路演稿，14 页 16:9，含逐页讲稿与时间码（约 14 分钟） |
| `code/` | 模块化 Python 实现（数据 → 信号 → 优化器 → 回测 → 指标 → 图表 → 报告） |
| `data/` | 清洗后的价格面板、对数收益、Fama–French 因子、资产池元数据 |
| `results/` | 报告与 PPT 中的每一个数字（CSV / JSON） |
| `figures/` | 11 张 200 dpi 图表，报告与 PPT 共用 |

## 核心结果（样本外：2007-01-31 至 2026-11-20，239 次月度再平衡）

| 策略 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | 卡玛 |
| --- | --- | --- | --- | --- | --- |
| RARB | 5.1% | 5.8% | 0.63 | −11.6% | 0.44 |
| 静态风险平价 | 5.1% | 6.8% | 0.54 | −17.5% | 0.29 |
| 60/40 | 7.5% | 11.6% | 0.55 | −34.2% | 0.22 |
| 等权 1/N | 5.4% | 9.3% | 0.45 | −26.9% | 0.20 |
| 标普 500（SPY） | 10.2% | 20.6% | 0.50 | −55.2% | 0.18 |

无杠杆，10 bp 双边成本，年换手 2.36 倍。2008 年 +3.4%（SPY −48.2%）；2022 年 −5.5%（60/40 −16.7%）。

## 代码结构

```
code/
├── data_pipeline.py     下载与清洗价格（雪球前复权）、构造收益、Fama–French 五因子
├── regime.py            两状态高斯 HMM（Baum–Welch、对数空间前向—后向），滚动窗口输出
│                        滤波压力概率并做因果 EWMA 平滑
├── signals.py           风险预算向量（平静/压力）、带滞回的趋势闸门、动量倾斜
├── optimizer.py         风险预算目标 + 换手惩罚 + 权重/波动率约束（SLSQP 求解）
├── backtest.py          月度滚动前推引擎、成本、净值、权重、换手
├── metrics.py           业绩指标、回撤、VaR/CVaR、CAPM 与 FF5 归因、危机窗口
├── run_project.py       一条命令：数据 → 信号 → 回测 → 基准 → 模块变体 → 稳健性网格
├── make_figures.py      生成报告用图表（200 dpi）
├── build_report.py      注入结果到 report_template.html，用无头 Chrome 打印英文 PDF
├── build_report_zh.py   注入结果到 report_template_zh.html，打印中文 PDF
└── build_deck.py        用 python-pptx 生成 14 页路演稿
```

`exp_design*.py` 与 `exp_smooth.py` 是参数搜索过程脚本，保留供审计，不属于主流水线。

## 复现方式

```powershell
pip install pandas numpy scipy matplotlib statsmodels scikit-learn python-pptx openpyxl
python code\run_project.py      # 约 4–6 分钟，读取 data_raw\ 缓存并重写 results\
python code\make_figures.py     # 重写 figures\
python code\build_report.py     # 重写英文 PDF（需 Chrome，公式需联网加载 MathJax）
python code\build_report_zh.py  # 重写中文 PDF
python code\build_deck.py       # 重写 RARB_Pitch_Deck.pptx
```

原始价格缓存在 `data_raw\`，清洗后的面板 `data\prices.csv` 可离线从这些文件重建，无需重新抓取。

## 方法概要

1. **信号一 · 状态概率。** 每月两个特征（按长期波动标度的股票收益、年化已实现波动率）输入两状态高斯 HMM。仅使用*滤波*概率，并以三个月半衰期平滑。每 12 个月用过去 60 个月重估。
2. **信号二 · 趋势参与。** 100 日移动平均加滞回（+1% 进入、−4% 退出），趋势破坏后快速撤出风险、修复后缓慢恢复。
3. **信号三 · 动量倾斜。** 12-1 个月收益的截面 z 分数，截断在 [0.25, 2.0]，τ = 0.4。
4. **优化。** min ½w′Σw − Σ bᵢ ln wᵢ + (λ/2)‖w − w_prev‖²，约束 1′w = 1、0 ≤ wᵢ ≤ c；再叠加状态相关波动率上限（目标 8% → 5.2%，L = 1.0，余额进国库券）与回撤节流。
5. **成本与约束。** 注水后单资产净值上限 15%，10 bp 双边成本，λ = 0.02 换手惩罚，月度在次一交易日收盘再平衡。

## 需要知道的局限

- 价格是 ETF 总收益（分红通过数据源前复权计入），因此策略是“基金代理”实现，而非个股层面的因子排序。
- 报告的夏普比率是“研究过程样本内”的数字：设计决策是在看过样本之后做出的。报告第 5 节（37 组完整重跑）能约束参数敏感性，但不能消除分析者偏差。
- Fama–French 因子为月度数据，相对其解释的收益滞后一个月。
