import numpy as np, pytest
from bench.data import demo_market
from bench.engine import run, Market
import algorithms
from bench.algorithm import registry, create

NAMES = ["buy_hold", "ma_crossover", "momentum", "mean_reversion", "online_logistic", "xgboost"]

def test_all_registered():
    assert set(NAMES) <= set(registry())

def test_unknown_name():
    with pytest.raises(KeyError, match="buy_hold"):
        create("nope")

@pytest.mark.parametrize("name", NAMES)
def test_no_lookahead(name):
    """Changing the future must not change anything that happened before it."""
    m = demo_market(days=600, stocks=6, seed=1)
    cut = 450
    o, c = m.open.copy(), m.close.copy()
    o.iloc[cut:] *= 3; c.iloc[cut:] *= 3
    a = run(create(name), m).equity
    b = run(create(name), Market(o, c)).equity
    k = cut - 252
    np.testing.assert_allclose(a.iloc[:k], b.iloc[:k])
    assert np.isfinite(a).all()
