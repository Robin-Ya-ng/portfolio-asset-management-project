"""
data_pipeline.py
----------------
Phase 1: data acquisition and cleaning for the multi-asset regime-aware
risk budgeting strategy (RARB).

Source
------
Daily OHLCV for US-listed ETFs are pulled from the Xueqiu public quote API
(``stock.xueqiu.com/v5/stock/chart/kline.json``) with ``type=before``
(= forward-adjusted / total-return adjusted prices, i.e. splits and cash
distributions are back-adjusted into the price series).

The Fama-French five factors (monthly) are pulled from Ken French's
Dartmouth data library.

Everything is cached under ``../data_raw`` and ``../data`` so the
backtest is fully reproducible offline.

Author: Group project, Portfolio and Asset Management
"""

from __future__ import annotations

import io
import json
import os
import time
import zipfile
from dataclasses import dataclass

import numpy as np
import pandas as pd
import requests

# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(ROOT, "data_raw")
DATA_DIR = os.path.join(ROOT, "data")
os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

# Universe: 13 liquid ETFs spanning equity, rates, credit, real assets and FX.
# All have continuous history from 2007 (HYG: Apr-2007, UUP: Feb-2007).
UNIVERSE = {
    "SPY": "US large-cap equity",
    "EFA": "Developed ex-US equity",
    "EEM": "Emerging market equity",
    "VNQ": "US REITs",
    "SHY": "US Treasury 1-3y",
    "IEF": "US Treasury 7-10y",
    "TLT": "US Treasury 20y+",
    "LQD": "US investment grade credit",
    "HYG": "US high yield credit",
    "TIP": "US TIPS",
    "GLD": "Gold",
    "USO": "Crude oil",
    "UUP": "US dollar index",
}

ASSET_CLASS = {
    "SPY": "Equity", "EFA": "Equity", "EEM": "Equity", "VNQ": "Equity",
    "SHY": "Rates", "IEF": "Rates", "TLT": "Rates",
    "LQD": "Credit", "HYG": "Credit", "TIP": "Credit",
    "GLD": "Commodity", "USO": "Commodity", "UUP": "FX",
}

START_DATE = "2004-01-01"

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                   "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"),
}


# --------------------------------------------------------------------------
# 1. Raw data download
# --------------------------------------------------------------------------
def _xq_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    s.get("https://xueqiu.com/", timeout=30)  # seeds xq_a_token cookie
    return s


def download_ticker(symbol: str, session: requests.Session) -> pd.DataFrame:
    """Download the full forward-adjusted daily history for one ticker."""
    cache = os.path.join(RAW_DIR, f"{symbol}.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, parse_dates=["date"]).set_index("date")

    rows: list[list] = []
    begin = int(pd.Timestamp.utcnow().timestamp() * 1000) + 86_400_000
    for _ in range(10):
        url = ("https://stock.xueqiu.com/v5/stock/chart/kline.json"
               f"?symbol={symbol}&begin={begin}&period=day&type=before"
               "&count=-1000&indicator=kline")
        resp = session.get(url, timeout=30)
        resp.raise_for_status()
        item = (resp.json().get("data") or {}).get("item") or []
        if not item:
            break
        rows = item + rows
        begin = item[0][0] - 86_400_000
        if len(item) < 1000:
            break
        time.sleep(0.35)

    if not rows:
        raise RuntimeError(f"no data returned for {symbol}")

    df = pd.DataFrame(rows, columns=["ts", "volume", "open", "high", "low",
                                     "close", "chg", "pct", "turnover",
                                     "amount", "vol_post", "amt_post"])
    df["date"] = pd.to_datetime(df["ts"], unit="ms").dt.tz_localize("UTC") \
        .dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    df = df[["date", "open", "high", "low", "close", "volume"]].drop_duplicates("date")
    df = df.sort_values("date").set_index("date")
    df.to_csv(cache)
    return df


def build_price_panel() -> pd.DataFrame:
    session = _xq_session()
    frames = {}
    for sym in UNIVERSE:
        px = download_ticker(sym, session)
        frames[sym] = px["close"].astype(float)
        print(f"{sym:4s} {px.index[0].date()} -> {px.index[-1].date()}  n={len(px)}")
    panel = pd.DataFrame(frames).sort_index()
    panel = panel.loc[panel.index >= pd.Timestamp(START_DATE)]
    # Keep a rectangular calendar (rows where at least one asset trades) and
    # forward-fill isolated missing quotes (early closes, halts). Assets that
    # did not exist yet stay NaN and are excluded from the investable set
    # until they have a full estimation window (HYG: Apr-2007, UUP: Feb-2007).
    panel = panel.dropna(how="all")
    panel = panel.ffill(limit=3)
    return panel


# --------------------------------------------------------------------------
# 2. Fama-French factors
# --------------------------------------------------------------------------
FF5_URL = ("https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
           "F-F_Research_Data_5_Factors_2x3_CSV.zip")


def build_ff5() -> pd.DataFrame | None:
    cache = os.path.join(DATA_DIR, "ff5_monthly.csv")
    if os.path.exists(cache):
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    try:
        content = requests.get(FF5_URL, headers=HEADERS, timeout=45).content
        zf = zipfile.ZipFile(io.BytesIO(content))
        name = zf.namelist()[0]
        raw = zf.read(name).decode("latin-1").splitlines()
    except Exception as exc:  # pragma: no cover - offline fallback
        print("Fama-French download failed:", exc)
        return None

    rows = []
    for line in raw:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 7 and parts[0].isdigit() and len(parts[0]) == 6:
            rows.append(parts[:7])
    df = pd.DataFrame(rows, columns=["ym", "Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"])
    df["date"] = pd.to_datetime(df["ym"], format="%Y%m")
    df = df.set_index("date").drop(columns=["ym"]).astype(float) / 100
    df.to_csv(cache)
    return df


# --------------------------------------------------------------------------
# 3. Returns and main entry point
# --------------------------------------------------------------------------
def build_all() -> dict[str, pd.DataFrame]:
    prices = build_price_panel()
    prices.to_csv(os.path.join(DATA_DIR, "prices.csv"))

    rets = np.log(prices).diff().dropna()
    rets.to_csv(os.path.join(DATA_DIR, "log_returns.csv"))

    ff5 = build_ff5()
    if ff5 is not None:
        ff5 = ff5.loc[ff5.index >= pd.Timestamp("2007-01-01")]
        ff5.to_csv(os.path.join(DATA_DIR, "ff5_monthly.csv"))

    meta = pd.DataFrame({
        "asset": list(UNIVERSE),
        "description": [UNIVERSE[k] for k in UNIVERSE],
        "asset_class": [ASSET_CLASS[k] for k in UNIVERSE],
    })
    meta.to_csv(os.path.join(DATA_DIR, "universe.csv"), index=False)

    print(f"\nprice panel: {prices.shape[0]} days x {prices.shape[1]} assets, "
          f"{prices.index[0].date()} -> {prices.index[-1].date()}")
    return {"prices": prices, "returns": rets, "ff5": ff5, "meta": meta}


if __name__ == "__main__":
    build_all()
