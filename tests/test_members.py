import sys, types
from pathlib import Path
import numpy as np, pandas as pd, pytest
import algorithms
from bench import data
from bench.algorithm import Algorithm, create, registry
from bench.engine import run, Market

NAMES = sorted(registry())


def market(close, member):
    idx = pd.date_range("2020-01-01", periods=len(close))
    cols = [f"S{i}" for i in range(len(close[0]))]
    c = pd.DataFrame(close, idx, cols, float)
    return Market(c.copy(), c, pd.DataFrame(member, idx, cols).astype(bool))


class Once(Algorithm):
    """Buys on the first day, then never trades by itself."""
    name = None
    def __init__(self, w): self.w = w
    def on_day(self, view):
        w, self.w = self.w, None
        return w


def test_stock_is_sold_at_the_open_when_it_leaves():
    m = market([[10, 10], [10, 10], [20, 10], [90, 10]], [[1, 1], [1, 1], [0, 1], [0, 1]])
    r = run(Once([.5, .5]), m, 1000, 0, warmup=1)
    assert r.equity.tolist() == pytest.approx([1000, 1500, 1500])   # sold at 20, misses 90
    assert r.trades == 3                                            # the other stock is untouched


def test_stock_that_stopped_trading_is_sold_at_its_last_price():
    m = market([[10], [30], [np.nan], [np.nan]], [[1], [1], [0], [0]])
    r = run(Once([1.0]), m, 1000, 0.01, warmup=1)
    assert r.trades == 2 and r.equity.iloc[-1] == pytest.approx(1000 / 1.01 * 0.99)


def test_holding_a_stock_outside_the_index_is_refused():
    with pytest.raises(ValueError, match="view.member"):
        run(Once([1.0]), market([[10]] * 3, [[0]] * 3), 1000, 0, warmup=1)


def test_buy_hold_moves_to_the_new_member():
    m = market([[10, 10], [10, 10], [10, 10], [10, 20]], [[1, 0], [1, 0], [0, 1], [0, 1]])
    r = run(create("buy_hold"), m, 1000, 0, warmup=1)
    assert r.equity.tolist() == pytest.approx([1000, 1000, 2000])


@pytest.mark.parametrize("name", NAMES)
def test_algorithms_respect_membership_and_do_not_look_ahead(name):
    m = data.demo_market(days=600, stocks=8, seed=1)
    member = pd.DataFrame(True, m.close.index, m.close.columns)
    member.iloc[:400, 0] = member.iloc[400:, 1] = False       # one swap
    member.iloc[:, 2] = False                                 # never a member
    a = run(create(name), Market(m.open, m.close, member)).equity   # raises if it buys a non-member
    c = m.close.copy(); c.iloc[:, 2] = np.linspace(1, 900, 600)     # its prices must not matter
    b = run(create(name), Market(m.open, c, member)).equity
    np.testing.assert_allclose(a, b)
    late = member.copy(); late.iloc[500:, 3] = False           # a later index change
    d = run(create(name), Market(m.open, m.close, late)).equity
    np.testing.assert_allclose(a.iloc[:500 - 252], d.iloc[:500 - 252])


def test_download_adds_extra_prices_and_load_applies_dates(tmp_path, monkeypatch, capsys):
    idx = pd.bdate_range("2024-01-01", periods=4, name="Date")
    cols = pd.MultiIndex.from_product([["Close", "Open"], ["A.NS", "B.NS"]], names=["Price", "Ticker"])
    asked = []
    def fake(tickers, **k):
        asked.extend(tickers); return pd.DataFrame(10.0, idx, cols)
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake))
    extra, members, db = tmp_path / "x.csv", tmp_path / "m.csv", tmp_path / "p.db"
    extra.write_text("date,ticker,open,close\n2000-01-03,OLD.NS,1,1\n2024-01-01,OLD.NS,5,6\n")
    members.write_text("ticker,start,end,company\nA.NS,2015-01-01,,A\nB.NS,2024-01-03,,B\n"
                       "OLD.NS,2015-01-01,2024-01-02,Old\nGONE.NS,2015-01-01,,Gone\nPAST.NS,2015-01-01,2016-01-01,Past\n")
    data.download(data.index_tickers(members), 10, db, None, extra)
    assert "OLD.NS" not in asked and "GONE.NS" in asked
    m = data.load(db, members)
    assert m.close["OLD.NS"].iloc[0] == 6 and len(m.close) == 4
    assert m.member["B.NS"].tolist() == [False, False, True, True]
    assert m.member["OLD.NS"].tolist() == [True, False, False, False]
    out = capsys.readouterr().out
    assert "GONE.NS, in the index for 4" in out and "PAST.NS, in" not in out


def test_the_shipped_list_always_has_about_50_members():
    spells = pd.read_csv(Path(__file__).parents[1] / "members" / "nifty50.csv", parse_dates=["start", "end"])
    for day in pd.date_range("2016-12-23", "2026-12-23", freq="7D"):
        on = spells[(spells.start <= day) & (spells.end.isna() | (spells.end > day))]
        assert len(on) == on.ticker.nunique() == 50, day
