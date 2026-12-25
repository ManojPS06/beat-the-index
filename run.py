#!/usr/bin/env python
"""Terminal entry point.  python run.py {download,list,test}"""
import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

import algorithms  # noqa: F401  (registers them)
from bench import data
from bench.algorithm import create, registry
from bench.engine import run
from bench.metrics import score
from bench.report import render

ROOT = Path(__file__).parent


def test(cfg, names, demo):
    market = data.demo_market() if demo else data.load(ROOT / cfg["database"], ROOT / cfg["members"],
                                                         ROOT / cfg["price_fixes"])
    algos = {n: create(n) for n in names}  # fail early on a typo
    algos.setdefault("buy_hold", create("buy_hold"))  # always shown for comparison
    algos = dict(sorted(algos.items(), key=lambda item: item[1].level))
    out = ROOT / cfg["results_dir"] / ("demo" if demo else "real")
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}

    def add(name, algo, prices, title=None):
        r = run(algo, prices, cfg["cash"], cfg["cost_rate"], cfg["warmup_days"])
        curves[name] = r.equity
        rows.append({"algorithm": name, "title": title or algo.title or name, "kind": algo.kind,
                     **score(r.equity, cfg["risk_free_rate"]),
                     "final_value": r.equity.iloc[-1], "trades": r.trades,
                     "costs": r.costs, "accuracy_pct": r.accuracy, "seconds": r.seconds})

    for name, algo in algos.items():
        print(f"running {algo.title or name} ...", flush=True)
        add(name, algo, market)
    if not demo and cfg.get("benchmark"):
        index = data.load_benchmark(ROOT / cfg["database"], market.close.index, cfg["warmup_days"])
        if index is not None:
            add("nifty_50_etf", create("buy_hold"), index, "Nifty 50 index fund")
    table = pd.DataFrame(rows)
    table.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "equity.csv", index_label="date")
    dates = market.close.index[cfg["warmup_days"]:]
    meta = {"demo": demo, "start": str(dates[0].date()),
            "end": str(dates[-1].date()), "stocks": market.close.shape[1], "config": cfg}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print("\n" + render(table, meta))
    print(f"\nSaved to {out}")


def main():
    p = argparse.ArgumentParser(description="beat-the-index: replay Nifty 50 history and compare algorithms")
    p.add_argument("command", choices=["download", "list", "test"])
    p.add_argument("--algo", default="all", help="'all' or comma-separated names")
    p.add_argument("--demo", action="store_true", help="use made-up data, no internet")
    a = p.parse_args()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    if a.command == "download":
        data.download(data.index_tickers(ROOT / cfg["members"]), cfg["years"], ROOT / cfg["database"],
                      cfg.get("benchmark"), ROOT / cfg["extra_prices"])
    elif a.command == "list":
        for name, cls in sorted(registry().items(), key=lambda item: item[1].level):
            print(f"{name:<18}{cls.title or name}")
    else:
        names = sorted(registry()) if a.algo == "all" else a.algo.split(",")
        try:
            test(cfg, names, a.demo)
        except (KeyError, ValueError) as e:
            raise SystemExit(f"Error: {e.args[0]}")


if __name__ == "__main__":
    main()
