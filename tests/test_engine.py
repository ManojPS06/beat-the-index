import numpy as np, pandas as pd, pytest
from bench.engine import run, Market
from bench.metrics import score
from bench.algorithm import Algorithm

def market(open_, close):
    idx = pd.date_range("2020-01-01", periods=len(close))
    cols = [f"S{i}" for i in range(len(close[0]))]
    return Market(pd.DataFrame(open_, idx, cols, float), pd.DataFrame(close, idx, cols, float))

class Always(Algorithm):
    name = None
    def __init__(self, w): self.w, self.seen = np.array(w, float), []
    def on_day(self, v):
        self.seen.append(len(v.close)); return self.w

def test_sees_only_the_past():
    a = Always([1.0]); run(a, market([[10]]*5, [[10]]*5), warmup=1)
    assert a.seen == [1, 2, 3, 4, 5]

def test_trades_at_next_open_not_todays_close():
    m = market([[10], [20], [20]], [[10], [20], [30]])
    r = run(Always([1.0]), m, cash=1000, cost_rate=0, warmup=1)
    assert r.equity.iloc[-1] == pytest.approx(1500)   # bought at 20, not 10

def test_costs_charged_and_cash_never_negative():
    r = run(Always([1.0]), market([[10]]*3, [[10]]*3), cash=1000, cost_rate=0.01, warmup=1)
    assert r.min_cash >= -1e-9
    assert r.equity.iloc[-1] == pytest.approx(1000/1.01)
    assert r.trades == 1                              # unchanged target, no churn

def test_missing_history_is_not_bought():
    n = np.nan
    r = run(Always([.5, .5]), market([[10, n]]*3, [[10, n]]*3), cash=1000, cost_rate=0, warmup=1)
    assert r.equity.iloc[-1] == pytest.approx(1000) and r.trades == 1

def test_score():
    s = score(pd.Series([100, 120, 90, 110], pd.date_range("2020-01-01", periods=4)))
    assert s["return_pct"] == pytest.approx(10)
    assert s["max_drop_pct"] == pytest.approx(-25)
