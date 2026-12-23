import sys, types
import numpy as np, pandas as pd
from bench import data


def test_download_then_load(tmp_path, monkeypatch):
    idx = pd.DatetimeIndex(["2024-01-01", "2024-01-02"], name="Date")
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["A.NS", "B.NS"]],
                                      names=["Price", "Ticker"])
    raw = pd.DataFrame(1.0, idx, cols)
    raw[("Close", "A.NS")] = [11.0, 12.0]
    raw[("Open", "A.NS")] = [10.0, 11.0]
    raw.loc[idx[0], pd.IndexSlice[:, "B.NS"]] = np.nan   # listed a day later
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: raw))
    db = tmp_path / "p.db"
    data.download(["A.NS", "B.NS"], 10, db)
    m = data.load(db)
    assert m.close["A.NS"].tolist() == [11.0, 12.0]
    assert m.open["A.NS"].tolist() == [10.0, 11.0]
    assert np.isnan(m.close["B.NS"].iloc[0]) and m.close["B.NS"].iloc[1] == 1.0
