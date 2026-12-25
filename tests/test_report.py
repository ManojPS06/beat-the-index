import pandas as pd, pytest
from bench.report import render, rupees


@pytest.mark.parametrize("value, text", [(0, "0"), (999, "999"), (1000, "1,000"), (2657398, "26,57,398"),
                                         (123456789, "12,34,56,789"), (-54321.4, "-54,321")])
def test_rupees(value, text):
    assert rupees(value) == text


def row(name, title, kind, rate):
    return {"algorithm": name, "title": title, "kind": kind, "return_pct": 10.0, "cagr_pct": rate, "sharpe": 0.5,
            "max_drop_pct": -20.0, "final_value": 1100000.0, "trades": 5, "costs": 100.0, "accuracy_pct": None}


META = {"demo": False, "start": "2020-01-01", "end": "2024-01-01", "stocks": 50,
        "config": {"cash": 1000000, "cost_rate": 0.001}}


def test_references_are_kept_apart_from_algorithms():
    text = render(pd.DataFrame([row("buy_hold", "No algorithm (same companies)", "reference", 12.0),
                                row("x", "Good one", "Fixed rules", 13.0), row("y", "Middle one", "Fixed rules", 11.0),
                                row("nifty_50_etf", "Nifty 50 index fund", "reference", 10.0)]), META)
    top, bottom = text.split("REFERENCE LINES")
    assert "Good one" in top and "+3.0" in top and "No algorithm" not in top
    assert "No algorithm (same companies)" in bottom and "Nifty 50 index fund" in bottom
    assert "2 of 2 algorithms beat the Nifty 50 index fund" in text
    assert "1 of 2 algorithms beat using no algorithm" in text
    assert text.isascii() and max(map(len, text.splitlines())) < 120   # fits any Windows terminal


def test_works_without_a_fund_or_algorithms():
    text = render(pd.DataFrame([row("buy_hold", "No algorithm (same companies)", "reference", float("nan"))]),
                  {**META, "demo": True})
    assert "DEMO MODE" in text and "RESULT" not in text
