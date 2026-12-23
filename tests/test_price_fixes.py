import sqlite3
import pandas as pd, pytest
from bench import data


def saved(tmp_path, prices):
    db, fixes = tmp_path / "p.db", tmp_path / "f.csv"
    days = pd.bdate_range("2024-01-01", periods=len(prices))
    with sqlite3.connect(db) as con:
        pd.DataFrame({"date": days, "ticker": "A.NS", "open": prices, "close": prices}).to_sql("prices", con, index=False)
    fixes.write_text("ticker,date,factor,reason\nA.NS,2024-01-03,0.5,x\nNOT.NS,2024-01-03,0.5,x\n")
    return db, fixes


def test_false_fall_is_removed(tmp_path):
    m = data.load(saved(tmp_path, [100.0, 110.0, 55.0, 66.0])[0], None, tmp_path / "f.csv")
    assert m.close["A.NS"].tolist() == pytest.approx([50, 55, 55, 66])
    assert m.open["A.NS"].tolist() == pytest.approx([50, 55, 55, 66])


def test_fix_is_skipped_once_the_source_is_right(tmp_path, capsys):
    db, fixes = saved(tmp_path, [50.0, 55.0, 55.0, 66.0])
    assert data.load(db, None, fixes).close["A.NS"].tolist() == [50, 55, 55, 66]
    assert "skipped" in capsys.readouterr().out
