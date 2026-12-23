"""Download to SQLite, load back, or make a synthetic market for offline tests."""
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .engine import Market


def download(tickers, years, db_path, benchmark=None):
    import yfinance as yf
    tickers = [*tickers, benchmark] if benchmark else list(tickers)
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
    is_bench = long["ticker"] == benchmark  # kept apart so algorithms cannot trade it
    stocks, bench = long[~is_bench], long[is_bench]
    with sqlite3.connect(db_path) as con:
        stocks.to_sql("prices", con, if_exists="replace", index=False)
        bench.to_sql("benchmark", con, if_exists="replace", index=False)
    print(f"Saved {len(stocks):,} rows for {stocks['ticker'].nunique()} stocks to {db_path}")
    if len(bench):
        print(f"Saved {len(bench):,} rows for the benchmark {benchmark}")


def load(db_path):
    if not Path(db_path).exists():
        raise SystemExit("No data yet. Run: python run.py download   (or add --demo to test offline)")
    with sqlite3.connect(db_path) as con:
        df = pd.read_sql("SELECT * FROM prices", con, parse_dates=["date"])
    close = df.pivot(index="date", columns="ticker", values="close").sort_index()
    open_ = df.pivot(index="date", columns="ticker", values="open").sort_index()
    keep = close.notna().sum(axis=1) >= close.shape[1] / 2  # drop stray holiday rows
    return Market(open_[keep], close[keep])


def load_benchmark(db_path, dates, warmup):
    """Benchmark prices on the stocks' dates as a one-column Market, or None if unusable."""
    with sqlite3.connect(db_path) as con:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE name = 'benchmark'").fetchone():
            print("WARNING: no index benchmark saved yet. Run: python run.py download")
            return None
        df = pd.read_sql("SELECT * FROM benchmark", con, parse_dates=["date"])
    if df.empty:
        print("WARNING: the index benchmark has no prices, so it is left out")
        return None
    name = df["ticker"].iloc[0]
    df = df.set_index("date").sort_index()
    usual = df["close"].rolling(11, center=True, min_periods=1).median()
    bad = ~(df["close"] / usual).between(0.5, 2)  # stray rows, e.g. at a tenth of the real price
    if bad.any():
        print(f"NOTE: ignoring {bad.sum()} bad {name} price(s): {', '.join(df.index[bad].strftime('%Y-%m-%d'))}")
        df = df[~bad]
    jump = df["close"].pct_change().abs().max()
    if jump > 0.25:  # the index has never moved this much in a day; likely an unadjusted split
        print(f"WARNING: {name} jumps {jump:.0%} in one day, so its prices look wrong and it is left out")
        return None
    close = df["close"].reindex(dates).ffill()
    if close.iloc[:warmup].isna().all():
        print(f"WARNING: {name} has no prices before scoring starts, so it is left out")
        return None
    return Market(df["open"].reindex(dates).to_frame(name), close.to_frame(name))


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
