import sys, types
import numpy as np, pandas as pd, pytest
import algorithms
from bench import data
from bench.algorithm import create
from bench.engine import run


def fake_yahoo(monkeypatch, etf_close):
    idx = pd.bdate_range("2024-01-01", periods=len(etf_close), name="Date")
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["A.NS", "ETF.NS"]], names=["Price", "Ticker"])
    raw = pd.DataFrame(10.0, idx, cols)
    raw[("Close", "ETF.NS")] = etf_close
    raw[("Open", "ETF.NS")] = etf_close
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: raw))
    return idx


def test_benchmark_is_kept_apart_from_the_stocks(tmp_path, monkeypatch):
    db = tmp_path / "p.db"
    idx = fake_yahoo(monkeypatch, [100.0, 100.0, 110.0, 120.0])
    data.download(["A.NS"], 10, db, "ETF.NS")
    assert list(data.load(db).close.columns) == ["A.NS"]        # algorithms cannot trade it
    r = run(create("buy_hold"), data.load_benchmark(db, idx, 2), 1000, 0, warmup=2)
    assert list(r.equity.index) == list(idx[2:])                 # same scored dates as the stocks
    assert r.equity.tolist() == pytest.approx([1000, 1000 * 120 / 110])


def test_missing_benchmark_days_keep_the_last_price(tmp_path, monkeypatch):
    db = tmp_path / "p.db"
    idx = fake_yahoo(monkeypatch, [100.0, 100.0, np.nan, 120.0])
    data.download(["A.NS"], 10, db, "ETF.NS")
    r = run(create("buy_hold"), data.load_benchmark(db, idx, 1), 1000, 0, warmup=1)
    assert r.equity.tolist() == pytest.approx([1000, 1000, 1200])


@pytest.mark.parametrize("prices", [[1000.0] * 12 + [100.0] * 12, [np.nan] * 4, [np.nan, np.nan, 10.0, 10.0]])
def test_unusable_benchmark_is_left_out(tmp_path, monkeypatch, capsys, prices):
    db = tmp_path / "p.db"
    idx = fake_yahoo(monkeypatch, prices)
    data.download(["A.NS"], 10, db, "ETF.NS")
    assert data.load_benchmark(db, idx, 2) is None
    assert "WARNING" in capsys.readouterr().out


def test_old_database_without_benchmark(tmp_path, monkeypatch, capsys):
    db = tmp_path / "p.db"
    idx = fake_yahoo(monkeypatch, [100.0] * 4)
    data.download(["A.NS"], 10, db)
    with data.sqlite3.connect(db) as con:
        con.execute("DROP TABLE benchmark")
    assert data.load_benchmark(db, idx, 2) is None
    assert "run.py download" in capsys.readouterr().out


def test_stray_bad_prices_are_ignored(tmp_path, monkeypatch, capsys):
    """Yahoo shows the fund at a tenth of its price for two days in December 2019."""
    db = tmp_path / "p.db"
    idx = fake_yahoo(monkeypatch, [100.0] * 10 + [10.0, 10.0] + [110.0] * 10)
    data.download(["A.NS"], 10, db, "ETF.NS")
    r = run(create("buy_hold"), data.load_benchmark(db, idx, 2), 1000, 0, warmup=2)
    assert r.equity.min() == pytest.approx(1000) and r.equity.iloc[-1] == pytest.approx(1100)
    assert "ignoring 2 bad" in capsys.readouterr().out
