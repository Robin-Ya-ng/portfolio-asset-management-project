"""Build the investment-committee pitch deck for the RARB strategy.

Run from the project root:  python code\\build_deck.py
Output: RARB_Pitch_Deck.pptx  (16:9, 14 slides, speaker notes with timings)
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
OUT = ROOT / "RARB_Pitch_Deck.pptx"

NAVY = RGBColor(0x12, 0x29, 0x3F)
INK = RGBColor(0x1B, 0x1B, 0x1B)
GREY = RGBColor(0x5A, 0x6B, 0x7D)
LIGHT = RGBColor(0xF3, 0xF6, 0xF9)
RULE = RGBColor(0xC8, 0xD2, 0xDC)
RED = RGBColor(0x8C, 0x3B, 0x32)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

HEAD_FONT = "Georgia"
BODY_FONT = "Segoe UI"

W, H = Inches(13.333), Inches(7.5)
ML, MR = Inches(0.78), Inches(0.78)
CW = W - ML - MR  # content width 11.77"


# ---------------------------------------------------------------- helpers ----
def new_deck() -> Presentation:
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    return prs


def blank(prs: Presentation):
    return prs.slides.add_slide(prs.slide_layouts[6])


def textbox(slide, x, y, w, h, text="", size=14, color=INK, font=BODY_FONT,
            bold=False, align=PP_ALIGN.LEFT, spacing=1.0, italic=False):
    tb = slide.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = 0
    tf.margin_top = tf.margin_bottom = 0
    lines = str(text).split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run()
        r.text = line
        f = r.font
        f.name, f.size, f.bold, f.italic = font, Pt(size), bold, italic
        f.color.rgb = color
    return tb


def rule(slide, x, y, w, color=RULE, weight=1.0):
    ln = slide.shapes.add_shape(1, x, y, w, Emu(int(Pt(weight)))
                                if False else Pt(weight))
    ln.line.fill.background()
    ln.fill.solid()
    ln.fill.fore_color.rgb = color
    ln.shadow.inherit = False
    return ln


def kicker(slide, text, y=Inches(0.42)):
    textbox(slide, ML, y, CW, Inches(0.22), text.upper(), size=9.5, color=GREY,
            bold=True, spacing=1.0)


def title(slide, text, y=Inches(0.70), size=None, w=None):
    if size is None:
        size = 27 if len(text) <= 50 else 24
    textbox(slide, ML, y, w or CW, Inches(0.9), text, size=size, color=NAVY,
            font=HEAD_FONT, bold=True, spacing=1.0)


def picture_fit(slide, name, x, y, max_w, max_h):
    path = FIG / name
    iw, ih = Image.open(path).size
    scale = min(max_w / iw, max_h / ih)
    w, h = int(iw * scale), int(ih * scale)
    return slide.shapes.add_picture(str(path), x + int((max_w - w) / 2),
                                    y + int((max_h - h) / 2), w, h)


def bullets(slide, x, y, w, items, size=13.5, gap=8, color=INK, lead_color=NAVY):
    tb = slide.shapes.add_textbox(x, y, w, Inches(0.4))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(0 if i == 0 else gap)
        p.line_spacing = 1.12
        r = p.add_run()
        r.text = "\u2022   " + it[0]
        r.font.name, r.font.size, r.font.bold = BODY_FONT, Pt(size), True
        r.font.color.rgb = lead_color
        if it[1]:
            r2 = p.add_run()
            r2.text = " " + it[1]
            r2.font.name, r2.font.size = BODY_FONT, Pt(size)
            r2.font.color.rgb = color
    return tb


def footnote(slide, text, y=Inches(6.94)):
    textbox(slide, ML, y, CW, Inches(0.3), text, size=8, color=GREY, italic=True)


def page_no(slide, n):
    textbox(slide, W - MR - Inches(0.5), Inches(6.94), Inches(0.5), Inches(0.3),
            str(n), size=9, color=GREY, align=PP_ALIGN.RIGHT)


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def kpi_row(slide, y, items, h=Inches(1.05)):
    n = len(items)
    gap = Inches(0.18)
    w = int((CW - gap * (n - 1)) / n)
    for i, (val, lab) in enumerate(items):
        x = ML + i * (w + gap)
        box = slide.shapes.add_shape(1, x, y, w, h)
        box.line.fill.background()
        box.fill.solid()
        box.fill.fore_color.rgb = LIGHT
        box.shadow.inherit = False
        bar = slide.shapes.add_shape(1, x, y, Pt(2.6), h)
        bar.line.fill.background()
        bar.fill.solid()
        bar.fill.fore_color.rgb = NAVY
        bar.shadow.inherit = False
        textbox(slide, x + Inches(0.12), y + Inches(0.10), w - Inches(0.2),
                Inches(0.46), val, size=20, color=NAVY, font=HEAD_FONT, bold=True)
        textbox(slide, x + Inches(0.12), y + Inches(0.58), w - Inches(0.2),
                Inches(0.4), lab.upper(), size=8, color=GREY, bold=True)


def table(slide, x, y, w, rows, col_w, header=True, size=10.5, row_h=Inches(0.32),
          align=None):
    n_r, n_c = len(rows), len(rows[0])
    shp = slide.shapes.add_table(n_r, n_c, x, y, w, row_h * n_r)
    tbl = shp.table
    tbl.first_row = header
    tbl.horz_banding = False
    total = sum(col_w)
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Emu(int(w * cw / total))
    for i in range(n_r):
        tbl.rows[i].height = row_h
        for j in range(n_c):
            cell = tbl.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.06)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = (align[j] if align else
                           (PP_ALIGN.RIGHT if j else PP_ALIGN.LEFT))
            r = p.add_run()
            r.text = str(rows[i][j])
            f = r.font
            f.name = BODY_FONT
            f.size = Pt(size)
            f.bold = bool(i == 0 and header) or (i == 1 and header)
            f.color.rgb = NAVY if i == 0 else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if i else LIGHT
    return tbl


# ----------------------------------------------------------------- slides ----
def s_title(prs):
    s = blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, W, H)
    bg.line.fill.background()
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.shadow.inherit = False

    textbox(s, ML, Inches(1.05), CW, Inches(0.3),
            "INVESTMENT COMMITTEE PITCH  \u00b7  MULTI-ASSET SYSTEMATIC",
            size=10, color=RGBColor(0x9F, 0xB1, 0xC4), bold=True)
    textbox(s, ML, Inches(1.62), Inches(9.6), Inches(2.0),
            "Allocating Risk,\nNot Capital", size=46, color=WHITE,
            font=HEAD_FONT, bold=True, spacing=1.02)
    textbox(s, ML, Inches(3.72), Inches(9.0), Inches(0.4),
            "RARB \u2014 Regime-Aware Risk Budgeting", size=19,
            color=RGBColor(0xD8, 0xE0, 0xE8), font=HEAD_FONT, italic=True)
    line = s.shapes.add_shape(1, ML, Inches(4.42), Inches(1.2), Pt(2))
    line.line.fill.background()
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0xB9, 0x8A, 0x3E)

    textbox(s, ML, Inches(4.75), Inches(9.4), Inches(1.0),
            "19.8 out-of-sample years  \u00b7  13 ETFs  \u00b7  monthly rebalancing  "
            "\u00b7  10 bp costs  \u00b7  no leverage", size=12.5,
            color=RGBColor(0xC5, 0xD0, 0xDC))
    textbox(s, ML, Inches(5.35), Inches(9.4), Inches(1.0),
            "5.1% CAGR   |   5.8% volatility   |   Sharpe 0.63   |   "
            "maximum drawdown \u201311.6%", size=12.5, color=WHITE, bold=True)

    textbox(s, ML, Inches(6.55), Inches(6.0), Inches(0.4),
            "Portfolio and Asset Management \u00b7 group project", size=10,
            color=RGBColor(0x8F, 0xA2, 0xB6))
    textbox(s, ML, Inches(6.90), Inches(7.0), Inches(0.4),
            "Completed with \u8c46\u5305\u7535\u8111\u7248 and DeepSeek V4.1", size=9,
            color=RGBColor(0x7C, 0x8E, 0xA2))
    textbox(s, W - MR - Inches(3.2), Inches(6.55), Inches(3.2), Inches(0.4),
            "Group members \u00b7 [names]", size=10,
            color=RGBColor(0x8F, 0xA2, 0xB6), align=PP_ALIGN.RIGHT)
    notes(s, "0:00-0:45  Open with the one-line thesis: we do not allocate capital, we allocate risk, "
             "and the two assumptions that make classic risk parity work are false in exactly the states that "
             "matter. Headline numbers first: 5.1% a year, 0.63 Sharpe, worst drawdown 11.6% against 55.2% "
             "for equities, over 19.8 out-of-sample years with no leverage.")
    return s


def s_problem(prs):
    s = blank(prs)
    kicker(s, "1  \u00b7  the problem with classic risk parity")
    title(s, "Risk parity sized risk with a map that goes stale")
    picture_fit(s, "fig9_correlation.png", ML, Inches(1.90), Inches(6.5), Inches(3.6))
    textbox(s, ML, Inches(5.30), Inches(6.5), Inches(0.5),
            "Average pairwise correlation across the 13 assets: about 0.10 in calm markets, "
            "0.35\u20130.40 in stress.", size=8.5, color=GREY, italic=True)
    textbox(s, ML, Inches(5.85), Inches(6.4), Inches(0.8),
            "\u201cThe diversification you measured in calm markets is the diversification you "
            "lose exactly when you need it.\u201d", size=12, color=NAVY, font=HEAD_FONT,
            italic=True, spacing=1.15)

    x2 = ML + Inches(6.95)
    bullets(s, x2, Inches(1.95), CW - Inches(6.95), [
        ("Fragile diversification.", "Positions are inverse-volatility; the covariance matrix that "
         "produced them assumes the calm regime is permanent."),
        ("The stock-bond hedge is conditional.", "It worked from 2000 to 2020 and inverted in 2022, "
         "when inflation forced central banks to raise rates."),
        ("Always fully invested.", "There is no mechanism to reduce total risk when the opportunity "
         "set deteriorates \u2014 only to reshuffle relative weights."),
    ], size=13, gap=16)
    footnote(s, "Our ETF panel, 2004\u20132026. Chart: average pairwise correlation of the 13 assets (63-day) against S&P 500 realised volatility.")
    page_no(s, 2)
    notes(s, "0:45-2:15  Set up the failure. Risk parity equalises risk contributions using a full-sample "
             "covariance estimate. Fine in calm markets; in a crisis correlations converge (chart left), so "
             "the portfolio is far riskier than advertised. In 2022 the bond leg stopped hedging. And the "
             "strategy never de-risks \u2014 it only re-shuffles. That is the gap we exploit.")
    return s


def s_architecture(prs):
    s = blank(prs)
    kicker(s, "2  \u00b7  the idea")
    title(s, "Three conditional layers replace one unconditional average")
    y = Inches(2.05)
    bw, bh = Inches(3.55), Inches(2.15)
    gap = Inches(0.42)
    boxes = [
        ("Signal 1", "Regime probability",
         "Two-state Gaussian Markov model. Filtered probability of the high-variance state, "
         "smoothed 3 months. Answers: when is diversification failing?"),
        ("Signal 2", "Trend participation",
         "100-day moving average with hysteresis (enter +1%, exit \u22124%). "
         "Answers: is this asset's own trend intact?"),
        ("Signal 3", "Momentum tilt",
         "12-1 month cross-sectional z-score, bounded 0.25\u20132.0, \u03c4 = 0.4. "
         "Answers: which admitted asset deserves more risk?"),
    ]
    for i, (tag, head, body) in enumerate(boxes):
        x = ML + i * (bw + gap)
        box = s.shapes.add_shape(1, x, y, bw, bh)
        box.line.color.rgb = RULE
        box.fill.solid()
        box.fill.fore_color.rgb = WHITE
        box.shadow.inherit = False
        textbox(s, x + Inches(0.22), y + Inches(0.18), bw - Inches(0.4), Inches(0.25),
                tag.upper(), size=8.5, color=GREY, bold=True)
        textbox(s, x + Inches(0.22), y + Inches(0.45), bw - Inches(0.4), Inches(0.4),
                head, size=15, color=NAVY, font=HEAD_FONT, bold=True)
        textbox(s, x + Inches(0.22), y + Inches(0.95), bw - Inches(0.44), Inches(1.2),
                body, size=11.5, color=INK, spacing=1.14)

    y2 = Inches(4.85)
    bar = s.shapes.add_shape(1, ML, y2, CW, Inches(0.80))
    bar.line.fill.background()
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.shadow.inherit = False
    textbox(s, ML + Inches(0.25), y2 + Inches(0.11), CW - Inches(0.5), Inches(0.30),
            "One convex optimisation \u2014 risk budgets in, weights out", size=13,
            color=WHITE, bold=True)
    textbox(s, ML + Inches(0.25), y2 + Inches(0.44), CW - Inches(0.5), Inches(0.28),
            "per-asset cap 15%   \u00b7   no leverage   \u00b7   turnover penalty   \u00b7   "
            "volatility ceiling   \u00b7   drawdown throttle", size=10,
            color=RGBColor(0xC5, 0xD0, 0xDC))
    textbox(s, ML, Inches(5.95), CW, Inches(0.5),
            "Every layer is re-estimated walk-forward. The budget map is the only discretionary input "
            "\u2014 and it is fixed before the test starts.", size=10.5, color=GREY, italic=True)
    footnote(s, "All signals use only information available at the rebalance date; nothing is fitted on full-sample data.")
    page_no(s, 3)
    notes(s, "2:15-3:45  This is the whole deck in one slide. We keep the risk-budgeting machinery "
             "\u2014 the convex optimiser, the risk-contribution identity, the constraints \u2014 and replace "
             "the assumption of stable risk with a measurement of instability. Three layers: a regime probability, "
             "a per-asset trend gate, and a momentum tilt. They feed one optimisation; there is no forecasting "
             "of returns anywhere.")
    return s


def s_regime(prs):
    s = blank(prs)
    kicker(s, "3  \u00b7  signal 1")
    title(s, "The regime model flags stress before it shows in P&L")
    picture_fit(s, "fig4_regime.png", ML, Inches(1.80), Inches(8.2), Inches(4.75))
    x2 = ML + Inches(8.55)
    bullets(s, x2, Inches(1.95), CW - Inches(8.55), [
        ("Model.", "Two states, two features (equity return scaled by long-run vol, realised vol). "
         "Baum\u2013Welch in log space, 3 restarts."),
        ("Output.", "Filtered, then causally EWMA-smoothed probability \u2014 allocations never flip "
         "on one print."),
        ("Refit.", "Every 12 months on a trailing 60-month window: the mapping itself is out-of-sample."),
        ("Reads.", "2008\u201309, 2011\u201312, 2015\u201316, 2018\u201319, March 2020, 2022."),
    ], size=10.5, gap=12)
    footnote(s, "Filtered probability of the stress state, 2004\u20132026, against S&P 500 (grey) and RARB (navy) drawdowns.")
    page_no(s, 4)
    notes(s, "3:45-5:00  Signal one. Two-state Gaussian HMM on equity level and volatility. The key discipline "
             "is that we only use the filtered probability \u2014 data up to each date \u2014 and we smooth it, "
             "because a regime switch does not deserve a 100% budget flip on a single observation. Refit every "
             "twelve months on a 60-month window so even the state labelling is walk-forward.")
    return s


def s_budget_map(prs):
    s = blank(prs)
    kicker(s, "4  \u00b7  the budget map")
    title(s, "In stress, risk moves to duration and gold")
    rows = [
        ["Asset", "Class", "Calm", "Stress", "Shift", "Why"],
        ["SPY", "Equity", "12%", "6%", "\u22126", "equity is the first thing to cut"],
        ["EFA", "Equity", "6%", "2%", "\u22123", "same, with an FX add-on"],
        ["EEM", "Equity", "4%", "1%", "\u22123", "highest beta to global liquidity"],
        ["VNQ", "Equity", "4%", "2%", "\u22122", "rate-sensitive, equity-correlated"],
        ["SHY", "Rates", "8%", "15%", "+7", "liquidity buffer, low duration"],
        ["IEF", "Rates", "14%", "22%", "+8", "core hedge, flight-to-quality"],
        ["TLT", "Rates", "6%", "11%", "+5", "crisis convexity"],
        ["LQD", "Credit", "10%", "9%", "\u22121", "spreads widen, but high quality"],
        ["HYG", "Credit", "8%", "3%", "\u22125", "credit beta collapses"],
        ["TIP", "Credit", "7%", "8%", "+0", "real rates fall in deflation"],
        ["GLD", "Cmdty", "8%", "12%", "+4", "non-sovereign store of value"],
        ["USO", "Cmdty", "3%", "2%", "\u22121", "demand shock destroys trend"],
        ["UUP", "FX", "2%", "4%", "+2", "the funding currency in stress"],
    ]
    table(s, ML, Inches(1.78), Inches(8.0), rows, [0.9, 0.95, 0.62, 0.68, 0.62, 3.4],
          row_h=Inches(0.355), size=10.5,
          align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT, PP_ALIGN.RIGHT, PP_ALIGN.RIGHT,
                 PP_ALIGN.RIGHT, PP_ALIGN.LEFT])
    x2 = ML + Inches(8.45)
    bullets(s, x2, Inches(1.90), CW - Inches(8.45), [
        ("Budgets, not weights.", "Every asset keeps a risk share; the state only decides how much."),
        ("Set by prior.", "The stress vector is an economic prior, not estimated from the crisis "
         "sample \u2014 so it cannot be fitted to the answer."),
        ("A governance decision.", "The committee can review and amend the map, which is why it is "
         "tested across the sensitivity grid."),
    ], size=11, gap=13)
    footnote(s, "Budgets are each asset's share of total portfolio risk; calm and stress vectors each sum to 100%. Full table in the report.")
    page_no(s, 5)
    notes(s, "5:00-6:00  The heart of the strategy is a risk-budget map. In calm, equity carries 22% of risk across "
             "SPY/EFA/EEM; in stress it carries 9%, and the difference goes to duration (IEF +8pp, TLT +5pp) and "
             "gold. We deliberately do not estimate the stress vector from 2008 \u2014 that would be fitting the answer. "
             "It is a prior, and we show the strategy works across the whole grid of alternatives.")
    return s


def s_construction(prs):
    s = blank(prs)
    kicker(s, "5  \u00b7  construction")
    title(s, "One convex problem turns budgets into weights")
    textbox(s, ML, Inches(1.75), Inches(7.3), Inches(0.5),
            "minimise    \u00bd w\u2032\u03a3w  \u2212  \u03a3 b\u209c ln w\u209c  +  (\u03bb/2) ||w \u2212 w\u209a\u2091\u1d57||\u00b2",
            size=16, color=NAVY, font=HEAD_FONT)
    textbox(s, ML, Inches(2.30), Inches(7.3), Inches(0.45),
            "subject to   1\u2032w = 1,   0 \u2264 w\u209c \u2264 c = 10.5%  (15% NAV cap after scaling)",
            size=16, color=NAVY, font=HEAD_FONT)
    bullets(s, ML, Inches(3.05), Inches(7.3), [
        ("Risk-budgeting core.", "The first two terms are the classical Spinu/Maillard problem: each asset "
         "contributes the risk we intended (KKT: w\u209c(\u03a3w)\u209c / w\u2032\u03a3w = b\u209c)."),
        ("Turnover penalty.", "\u03bb = 0.02: small enough not to distort the allocation, large enough to kill "
         "marginal trades whose risk benefit is below the 10 bp cost."),
        ("Volatility ceiling.", "Scaled to an 8% target that tightens in stress (8% \u2192 5.2%); no "
         "leverage, residual held in T-bills."),
        ("Why it matters.", "Ex-ante risk contributions are an output of the optimiser, not a hope "
         "\u2014 what we report is what we hold."),
    ], size=11.5, gap=13)

    x2 = ML + Inches(7.75)
    box_rows = [["Parameter", "Specification"], ["Covariance", "Ledoit\u2013Wolf, 252 days"],
                ["Rebalance", "monthly, next-day close"], ["Costs", "10 bp round trip"],
                ["Cap", "15% of NAV per asset"], ["Leverage", "none (L = 1.0)"],
                ["Cash", "T-bills, residual"], ["Universe", "13 liquid US ETFs"],
                ["Gross exposure", "88% of NAV"]]
    table(s, x2, Inches(1.85), CW - Inches(7.75), box_rows, [1.25, 1.75],
          row_h=Inches(0.46), size=10.5, align=[PP_ALIGN.LEFT, PP_ALIGN.LEFT])
    footnote(s, "s.t. \u03a3 = annualised Ledoit\u2013Wolf covariance of the trailing 252 trading days; w\u209a\u2091\u1d57 = drifted previous weights.")
    page_no(s, 6)
    notes(s, "6:00-7:15  How it becomes a portfolio: one convex program. The quadratic risk term plus the "
             "log-barrier risk-budget term, a turnover penalty on distance from drifted weights, box constraints, "
             "and a volatility ceiling that tightens with the regime probability. The first-order condition is "
             "the risk-contribution identity, so the ex-ante risk attribution is an output, not a hope.")
    return s


def s_backtest(prs):
    s = blank(prs)
    kicker(s, "6  \u00b7  evidence")
    title(s, "Nineteen out-of-sample years, an honest set-up")
    items = [
        ("Sample.", "Prices Jan 2004 \u2013 Nov 2026; out-of-sample Jan 2007 \u2013 Nov 2026, 239 monthly "
         "rebalances, 19.8 years."),
        ("Walk-forward.", "HMM refit every 12 months on 60 months; covariance on the trailing 252 days; "
         "signals executed at the close of the next trading day."),
        ("Crises included.", "2008\u201309, the 2011 euro crisis, 2015\u201316, 2018\u201319, March 2020 "
         "and the 2022 inflation shock."),
        ("Benchmarks.", "S&P 500 (SPY), 60/40, equal weight 1/N, and a static risk parity run through "
         "the same optimiser."),
        ("Costs.", "10 bp round trip on traded notional; realised drag 0.24% a year on 2.36x turnover."),
    ]
    bullets(s, ML, Inches(1.85), Inches(7.0), items, size=12.5, gap=15)

    x2 = ML + Inches(7.45)
    wcol = CW - Inches(7.45)
    stats = [("19.8", "years out of sample"), ("239", "monthly rebalances"),
             ("4", "benchmarks on the same dates")]
    y = Inches(1.90)
    for val, lab in stats:
        textbox(s, x2, y, wcol, Inches(0.42), val, size=21, color=NAVY, font=HEAD_FONT, bold=True)
        textbox(s, x2, y + Inches(0.44), wcol, Inches(0.3), lab.upper(), size=8, color=GREY, bold=True)
        y += Inches(0.94)

    textbox(s, x2, Inches(5.05), wcol, Inches(1.7),
            "Why the set-up matters more than the result: every design decision we made was taken after "
            "seeing 19 years of data, so the reported Sharpe is an in-sample-of-the-research-process "
            "number. Walk-forward removes parameter fitting, not the analyst's own bias.",
            size=10, color=GREY, spacing=1.2)
    footnote(s, "Vendor-adjusted total-return prices (splits and distributions back-adjusted); risk-free rate from the Fama\u2013French library.")
    page_no(s, 7)
    notes(s, "7:15-8:15  Credibility first: what the test actually is. Walk-forward, monthly, costs charged "
             "on traded notional, all four benchmarks run on the same dates. Then be honest \u2014 we made "
             "design decisions after seeing the sample; the sensitivity grid mitigates it, but an allocator "
             "should expect delivery below the backtest.")
    return s


def s_result_curve(prs):
    s = blank(prs)
    kicker(s, "7  \u00b7  result")
    title(s, "It compounds slower than equities and loses far less")
    picture_fit(s, "fig1_nav.png", ML, Inches(1.72), Inches(8.35), Inches(3.55))
    kpi_row(s, Inches(5.55), [
        ("5.1%", "CAGR, 19.8 years"), ("5.8%", "volatility"),
        ("0.63", "Sharpe"), ("\u221211.6%", "max drawdown")],
        h=Inches(1.05))
    textbox(s, ML + Inches(8.65), Inches(1.95), CW - Inches(8.65), Inches(3.2),
            "Terminal wealth is 2.7x the starting capital, against 7x for equities \u2014 but the path "
            "never loses more than 11.6%, and it never needs a leverage line to get there.",
            size=12, color=INK, spacing=1.2)
    footnote(s, "Growth of $1, log scale, Jan-2007 = 1.0. Net of 10 bp round-trip costs; monthly rebalancing; unlevered.")
    page_no(s, 8)
    notes(s, "8:15-9:15  The headline. Cumulative growth of a dollar on a log axis. Read it as a risk product "
             "rather than a return product: we give up roughly half of the equity CAGR and take roughly a "
             "quarter of the drawdown. For a multi-asset mandate that is the trade being proposed.")
    return s


def s_result_table(prs):
    s = blank(prs)
    kicker(s, "8  \u00b7  result")
    title(s, "Better risk-adjusted returns than every benchmark we ran")
    rows = [
        ["Strategy", "CAGR", "Volatility", "Sharpe", "Sortino", "Max DD", "Calmar", "VaR 99%"],
        ["RARB", "5.1%", "5.8%", "0.63", "0.84", "\u221211.6%", "0.44", "1.0%"],
        ["Static risk parity", "5.1%", "6.8%", "0.54", "0.72", "\u221217.5%", "0.29", "1.1%"],
        ["60/40", "7.5%", "11.6%", "0.55", "0.68", "\u221234.2%", "0.22", "2.0%"],
        ["1/N", "5.4%", "9.3%", "0.45", "0.60", "\u221226.9%", "0.20", "1.6%"],
        ["S&P 500", "10.2%", "20.6%", "0.50", "0.61", "\u221255.2%", "0.18", "3.6%"],
    ]
    table(s, ML, Inches(1.95), CW, rows, [2.0, 1.0, 1.1, 0.95, 1.0, 1.05, 1.0, 1.0],
          row_h=Inches(0.52), size=12)
    bullets(s, ML, Inches(5.25), Inches(7.4), [
        ("Same return as static risk parity, 1.5 points less volatility.",
         "The regime and trend layers do not buy return; they buy risk control."),
        ("A third of the 60/40 drawdown, a fifth of the equity drawdown.",
         "And a 0.63 Sharpe against 0.55 and 0.50."),
    ], size=11.5, gap=10)
    textbox(s, ML + Inches(7.9), Inches(5.25), CW - Inches(7.9), Inches(1.4),
            "The distribution of returns also improves: 99% one-day VaR is 1.0% of NAV, not 2%, and "
            "turnover at 2.36x a year is what it costs to hold that protection.",
            size=11.5, color=INK, spacing=1.2)
    footnote(s, "Out-of-sample 31 Jan 2007 \u2013 20 Nov 2026, 239 rebalances; Sharpe computed against the one-month T-bill.")
    page_no(s, 9)
    notes(s, "9:15-10:15  Same story in numbers. Note the row that matters most: static risk parity earns the "
             "same 5.1% but with 6.8% volatility and a 17.5% drawdown; the conditional layers cut both without "
             "giving up the return. Against 60/40 and equities the gain is in Sharpe and in the tail.")
    return s


def s_crisis(prs):
    s = blank(prs)
    kicker(s, "9  \u00b7  the case for the mandate")
    title(s, "It is already defensive in the states that hurt")
    picture_fit(s, "fig11_crisis.png", ML, Inches(1.80), Inches(7.6), Inches(4.2))
    x2 = ML + Inches(8.0)
    bullets(s, x2, Inches(1.95), CW - Inches(8.0), [
        ("GFC 2008.", "+3.4% while equities lose 48.2% and 60/40 loses 29.8%. The trend gate shuts "
         "equity, credit and oil as their trends break; the regime map moves risk to duration and gold."),
        ("2022 inflation shock.", "\u22125.5% against \u221216.7% for 60/40. Bonds were the problem: "
         "the trend gate removed \u221210.3% of the loss, the regime model alone did not."),
        ("COVID crash.", "\u22120.2% against \u221213.5% for equities, with the fastest recovery of the "
         "sample in the following 18 months."),
    ], size=11, gap=11)
    footnote(s, "Window returns and in-window maximum drawdowns; variant columns and full table in the report (Table 4).")
    page_no(s, 10)
    notes(s, "10:15-11:30  This is the slide an investment committee should test us on. 2008: positive. 2022: "
             "down 5.5% when the classic hedge lost 16.7% \u2014 and note the decomposition: in 2022 it is the "
             "trend gate, not the regime model, that saves us, because a bond's trend broke while its vol was "
             "still low. March 2020: flat.")
    return s


def s_attribution(prs):
    s = blank(prs)
    kicker(s, "10  \u00b7  does the alpha exist")
    title(s, "The result is not a disguised value or size bet")
    bullets(s, ML, Inches(1.90), Inches(6.3), [
        ("CAPM vs equities.", "\u03b1 = 2.0% a year (t = 1.96), \u03b2 = 0.17, R\u00b2 = 0.28. "
         "Roughly a sixth of market risk."),
        ("CAPM vs 60/40.", "\u03b1 = 1.5% a year (t = 1.62), \u03b2 = 0.34, R\u00b2 = 0.43."),
        ("Fama\u2013French five factor.", "\u03b1 = 1.6% (t = 1.61); HML \u22120.08 (t = \u22122.58), "
         "CMA +0.09 (t = 1.89). Long duration and short cyclical value explain part of it, not all."),
        ("Read honestly.", "No factor exposure is large enough to absorb the result, but the t-statistics "
         "sit at the edge of significance \u2014 consistent with a risk-control strategy, not a return "
         "forecast."),
    ], size=12, gap=12)

    x2 = ML + Inches(6.7)
    rows = [["Regression", "\u03b1 (ann.)", "t(\u03b1)", "\u03b2", "R\u00b2"],
            ["vs SPY", "2.0%", "1.96", "0.17", "0.28"],
            ["vs 60/40", "1.5%", "1.62", "0.34", "0.43"],
            ["FF5 (RARB)", "1.6%", "1.61", "0.17", "0.29"]]
    table(s, x2, Inches(2.05), CW - Inches(6.7), rows, [1.6, 1.1, 1.0, 0.9, 0.8],
          row_h=Inches(0.46), size=11)
    textbox(s, x2, Inches(4.35), CW - Inches(6.7), Inches(2.0),
            "What we would not claim: that this is a source of alpha independent of risk. It is a better "
            "way to hold the same risk premia \u2014 which is exactly what a multi-asset mandate needs.",
            size=11.5, color=GREY, spacing=1.2)
    footnote(s, "Newey\u2013West (3 lags) standard errors; monthly excess returns, 2007\u20132026.")
    # five-factor loadings strip
    y = Inches(5.30)
    rule(s, ML, y - Inches(0.10), CW, color=RULE)
    textbox(s, ML, y, Inches(2.0), Inches(0.3), "FAMA\u2013FRENCH FIVE LOADINGS", size=8,
            color=GREY, bold=True)
    loads = [("Mkt", "0.18"), ("SMB", "\u22120.01"), ("HML", "\u22120.08"), ("RMW", "+0.05"),
             ("CMA", "+0.09")]
    x = ML
    for name, val in loads:
        textbox(s, x, y + Inches(0.38), Inches(1.4), Inches(0.4), val, size=17,
                color=NAVY, font=HEAD_FONT, bold=True)
        textbox(s, x, y + Inches(0.80), Inches(1.4), Inches(0.3), name.upper(), size=8,
                color=GREY, bold=True)
        x += Inches(1.55)
    textbox(s, ML + Inches(7.9), y + Inches(0.35), CW - Inches(7.9), Inches(0.9),
            "HML is significant (t = \u22122.58) and CMA is close (t = 1.89): long duration, "
            "short cyclical value. Real, but not the whole story.", size=10, color=GREY, spacing=1.2)
    page_no(s, 11)
    notes(s, "11:30-12:15  Anticipate the obvious challenge: is this just value or low beta in disguise? "
             "Five-factor regression leaves a 1.6% alpha at t = 1.6 with only modest HML/CMA loadings. "
             "Be explicit that we do not claim factor-independent alpha.")
    return s


def s_robustness(prs):
    s = blank(prs)
    kicker(s, "11  \u00b7  robustness")
    title(s, "It survives every parameter we would plausibly choose")
    picture_fit(s, "fig8_robustness.png", ML, Inches(1.75), Inches(8.6), Inches(4.35))
    x2 = ML + Inches(8.95)
    bullets(s, x2, Inches(1.90), CW - Inches(8.95), [
        ("37 specifications.", "Median Sharpe 0.63, range 0.48\u20130.67; 32 of 37 beat 60/40."),
        ("Costs at 20 bp.", "Sharpe 0.59 \u2014 still above the benchmark."),
        ("Leverage does not help.", "Gross 1.5 gives 0.53 and an 18.5% drawdown."),
        ("One real outlier.", "Quarterly rebalancing: 0.38. Overlays must run monthly."),
    ], size=11, gap=11)
    footnote(s, "Each point re-runs the entire walk-forward backtest with one parameter changed; base case marked by the dotted line.")
    page_no(s, 12)
    notes(s, "12:15-13:00  Sensitivity is the answer to data snooping. Thirty-seven full re-runs, one parameter "
             "changed at a time. Median 0.63, range 0.48 to 0.67, beats 60/40 in 32 of 37. The one genuine "
             "outlier is quarterly rebalancing \u2014 the overlays decay within the quarter \u2014 which is an "
             "operational constraint, not a modelling preference.")
    return s


def s_risks(prs):
    s = blank(prs)
    kicker(s, "12  \u00b7  what could go wrong")
    title(s, "Where the strategy breaks, and what it would cost")
    col_w = Inches(5.7)
    left = [
        ("Model risk.", "Two states, two features. Slow-moving inflation (2021) is read as calm; "
         "the trend gate is the backstop, and it is the gate that saves 2022."),
        ("The budget map is a prior.", "Changing the stress vector moves crisis returns by several "
         "points; it is a governance decision, not a calibrated parameter."),
        ("Capacity.", "2\u20133 bn in cash-ETF implementation at 5% participation; the binding constraint "
         "is credit and commodity spreads in stress, where 10 bp is optimistic."),
    ]
    right = [
        ("Behavioural bias in our own test.", "We iterated on 19 years of data. Expect live delivery "
         "below 0.63 Sharpe."),
        ("Regime mislabelling at turning points.", "Probability is smoothed \u2014 deliberately \u2014 "
         "so the switch is late by weeks, not days."),
        ("What we would do next.", "Treasury futures for the duration sleeve, an FX hedge overlay, "
         "three states with macro features, and a paper-trade record from today's configuration."),
    ]
    bullets(s, ML, Inches(1.90), col_w, left, size=12, gap=14)
    bullets(s, ML + col_w + Inches(0.45), Inches(1.90), col_w, right, size=12, gap=14)
    kpi_row(s, Inches(5.05), [("88%", "average gross exposure"), ("38%", "months in stress state"),
                              ("2.36x", "annual turnover"), ("0.24%", "cost drag per year")],
            h=Inches(0.95))
    footnote(s, "Capacity estimate assumes 5% participation of average daily volume; full discussion in Section 6 of the report.")
    page_no(s, 13)
    notes(s, "13:00-14:00  Show the seams. Three risks on the left, three on the right. The one we would "
             "emphasise to a committee: 2021 was classified calm while inflation accelerated \u2014 the regime "
             "model alone would have kept us bond-heavy into the shock, and the trend gate is what prevented it. "
             "That is why we do not rely on the regime model alone.")
    return s


def s_close(prs):
    s = blank(prs)
    bg = s.shapes.add_shape(1, 0, 0, W, H)
    bg.line.fill.background()
    bg.fill.solid()
    bg.fill.fore_color.rgb = NAVY
    bg.shadow.inherit = False
    textbox(s, ML, Inches(1.15), Inches(8.6), Inches(0.3),
            "THE PROPOSAL", size=10, color=RGBColor(0x9F, 0xB1, 0xC4), bold=True)
    textbox(s, ML, Inches(1.55), Inches(9.4), Inches(2.2),
            "Fund a risk-budgeting sleeve\nthat is conditional, not static.",
            size=34, color=WHITE, font=HEAD_FONT, bold=True, spacing=1.05)
    line = s.shapes.add_shape(1, ML, Inches(3.55), Inches(1.2), Pt(2))
    line.line.fill.background()
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(0xB9, 0x8A, 0x3E)

    items = [
        ("Allocation ask.", "5\u201310% of the multi-asset book, monthly oversight, no leverage line."),
        ("Evidence.", "5.1% CAGR, Sharpe 0.63, \u221211.6% worst drawdown over 19.8 out-of-sample years."),
        ("Governance.", "The budget map is a documented prior the committee can review and amend."),
    ]
    y = Inches(3.95)
    for head, body in items:
        textbox(s, ML, y, Inches(1.95), Inches(0.35), head, size=11, color=RGBColor(0xB9, 0x8A, 0x3E), bold=True)
        textbox(s, ML + Inches(2.05), y, Inches(7.6), Inches(0.5), body, size=12, color=WHITE)
        y += Inches(0.68)

    textbox(s, ML, Inches(6.6), Inches(8.0), Inches(0.4),
            "Questions \u2014 including the ones we have not answered.", size=11,
            color=RGBColor(0x8F, 0xA2, 0xB6), italic=True)
    textbox(s, W - MR - Inches(4.2), Inches(6.72), Inches(4.2), Inches(0.4),
            "Completed with \u8c46\u5305\u7535\u8111\u7248 and DeepSeek V4.1", size=9,
            color=RGBColor(0x7C, 0x8E, 0xA2), align=PP_ALIGN.RIGHT)
    notes(s, "14:00-15:00  Close with the ask, not a summary: a 5-10% sleeve, monthly oversight, no leverage "
             "line. Then invite the hard questions \u2014 capacity, the 2022 drawdown, and the fact that the "
             "reported Sharpe is a research-process number.")
    return s


# ------------------------------------------------------------------ main -----
def main():
    prs = new_deck()
    s_title(prs)
    s_problem(prs)
    s_architecture(prs)
    s_regime(prs)
    s_budget_map(prs)
    s_construction(prs)
    s_backtest(prs)
    s_result_curve(prs)
    s_result_table(prs)
    s_crisis(prs)
    s_attribution(prs)
    s_robustness(prs)
    s_risks(prs)
    s_close(prs)
    prs.save(OUT)
    print(f"saved {OUT} with {len(prs.slides.__iter__.__self__._sldIdLst)} slides")


if __name__ == "__main__":
    main()
