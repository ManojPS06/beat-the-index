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

ROOT = Path(__file__).parent


def test(cfg, names, demo):
    market = data.demo_market() if demo else data.load(ROOT / cfg["database"], ROOT / cfg["members"],
                                                         ROOT / cfg["price_fixes"])
    algos = {n: create(n) for n in names}  # fail early on a typo
    out = ROOT / cfg["results_dir"] / ("demo" if demo else "real")
    out.mkdir(parents=True, exist_ok=True)
    rows, curves = [], {}

    def add(name, algo, prices):
        r = run(algo, prices, cfg["cash"], cfg["cost_rate"], cfg["warmup_days"])
        curves[name] = r.equity
        rows.append({"algorithm": name, **score(r.equity, cfg["risk_free_rate"]),
                     "final_value": r.equity.iloc[-1], "trades": r.trades,
                     "costs": r.costs, "accuracy_pct": r.accuracy, "seconds": r.seconds})

    for name, algo in algos.items():
        print(f"running {name} ...", flush=True)
        add(name, algo, market)
    if not demo and cfg.get("benchmark"):
        index = data.load_benchmark(ROOT / cfg["database"], market.close.index, cfg["warmup_days"])
        if index is not None:
            add("nifty_50_etf", create("buy_hold"), index)
    table = pd.DataFrame(rows).sort_values("sharpe", ascending=False)
    table.to_csv(out / "summary.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "equity.csv", index_label="date")
    dates = market.close.index[cfg["warmup_days"]:]
    meta = {"demo": demo, "start": str(dates[0].date()),
            "end": str(dates[-1].date()), "stocks": market.close.shape[1], "config": cfg}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    print()
    if demo:
        print("*** DEMO MODE: random made-up prices. These numbers mean nothing. ***")
    print(f"Scored {meta['start']} to {meta['end']}, {meta['stocks']} stocks"
          + ("" if demo else ", each traded only while it was in the Nifty 50") + "\n")
    fmt = {"return_pct": "{:.1f}", "cagr_pct": "{:.1f}", "sharpe": "{:.2f}",
           "max_drop_pct": "{:.1f}", "final_value": "{:,.0f}", "trades": "{:,}",
           "costs": "{:,.0f}", "accuracy_pct": "{:.1f}", "seconds": "{:.1f}"}
    shown = table.copy()
    for col, f in fmt.items():
        shown[col] = shown[col].map(lambda v, f=f: "-" if pd.isna(v) else f.format(v))
    print(shown.to_string(index=False))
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
        print("\n".join(sorted(registry())))
    else:
        names = sorted(registry()) if a.algo == "all" else a.algo.split(",")
        try:
            test(cfg, names, a.demo)
        except (KeyError, ValueError) as e:
            raise SystemExit(f"Error: {e.args[0]}")


if __name__ == "__main__":
    main()
