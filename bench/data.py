"""Download to SQLite, load back, or make a synthetic market for offline tests."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Market


def download(tickers, years, db_path):
    import yfinance as yf
    raw = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=True, threads=False)
    if raw is None or raw.empty:
        raise SystemExit("Download returned no data. Check your internet, or run: pip install -U yfinance")
    long = raw[["Open", "Close"]].stack(level=1, future_stack=True).dropna().reset_index()
    long.columns = ["date", "ticker", *long.columns[2:]]
    long = long.rename(columns={"Open": "open", "Close": "close"})[["date", "ticker", "open", "close"]]
    if long.empty:
        raise SystemExit("Download returned no usable prices.")
    missing = sorted(set(tickers) - set(long["ticker"]))
    if missing:
        print(f"WARNING: no data for {', '.join(missing)}")
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as con:
        long.to_sql("prices", con, if_exists="replace", index=False)
    print(f"Saved {len(long):,} rows for {long['ticker'].nunique()} stocks to {db_path}")


def load(db_path):
    if not Path(db_path).exists():
        raise SystemExit("No data yet. Run: python run.py download   (or add --demo to test offline)")
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql("SELECT * FROM prices", con, parse_dates=["date"])
    close = df.pivot(index="date", columns="ticker", values="close").sort_index()
    open_ = df.pivot(index="date", columns="ticker", values="open").sort_index()
    keep = close.notna().sum(axis=1) >= close.shape[1] / 2  # drop stray holiday rows
    return Market(open_[keep], close[keep])


def demo_market(days=2500, stocks=50, seed=42):
    """Random walks. Good for testing the code, meaningless as market results."""
    rng = np.random.default_rng(seed)
    daily = rng.normal(0.0004, 0.018, (days, stocks)) + rng.normal(0, 0.008, (days, 1))
    close = 500 * np.exp(np.cumsum(daily, axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.004, close.shape))
    close[:days // 5, -1] = open_[:days // 5, -1] = np.nan  # a late listing
    idx = pd.bdate_range("2016-01-01", periods=days)
    cols = [f"DEMO{i:02d}" for i in range(stocks)]
    return Market(pd.DataFrame(open_, idx, cols), pd.DataFrame(close, idx, cols))
