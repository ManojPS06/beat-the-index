"""Terminal display. Takes finished results and only formats them, so a UI can replace it."""
import pandas as pd

COLUMNS = [  # heading, width; a full line fits the 120 columns of a Windows terminal
    ("Final value", 12), ("Total", 8), ("Per year", 9), ("vs fund", 8), ("Sharpe", 7),
    ("Worst fall", 11), ("Trades", 8), ("Costs paid", 11), ("Right calls", 12)]
NAME_WIDTH = 30

GUIDE = """HOW TO READ THIS
  Final value  What the starting money became, after costs
  Total        Gain or loss over the whole period
  Per year     The same gain as a steady yearly rate
  vs fund      Yearly rate minus the index fund's, in percentage points. Above 0 = beat the fund
  Sharpe       Return for the risk taken. Higher is better
  Worst fall   Biggest drop from a peak to a later low
  Trades       Number of buys and sells
  Costs paid   Total trading costs, already taken out of the final value
  Right calls  How often next-day up/down was predicted correctly. 50% = coin flip"""


def rupees(value):
    """1234567 -> 12,34,567"""
    digits = f"{abs(round(value))}"
    head, tail = digits[:-3], digits[-3:]
    while head:
        head, tail = head[:-2], f"{head[-2:]},{tail}"
    return ("-" if round(value) < 0 else "") + tail


def line(cells, name=""):
    return f"  {name:<{NAME_WIDTH}}" + "".join(f"{c:>{w}}" for c, (_, w) in zip(cells, COLUMNS))


def row(r, fund_rate):
    def show(value, pattern):
        return "-" if pd.isna(value) else pattern.format(value)
    ahead = r["cagr_pct"] - fund_rate if fund_rate is not None and r["algorithm"] != "nifty_50_etf" else None
    return line([rupees(r["final_value"]), show(r["return_pct"], "{:.1f}%"), show(r["cagr_pct"], "{:.1f}%"),
                 show(ahead, "{:+.1f}"), show(r["sharpe"], "{:.2f}"), show(r["max_drop_pct"], "{:.1f}%"),
                 f"{r['trades']:,}", rupees(r["costs"]), show(r["accuracy_pct"], "{:.1f}%")], r["title"])


def verdict(algos, fund_rate, same_rate):
    parts = []
    for rate, label in [(fund_rate, "the Nifty 50 index fund"), (same_rate, "using no algorithm")]:
        if rate is not None and len(algos):
            parts.append(f"  {(algos['cagr_pct'] > rate).sum()} of {len(algos)} algorithms beat {label} on yearly return")
    return "\n".join(parts)


def render(table, meta):
    """table: one row per run, as saved in summary.csv. meta: as saved in meta.json."""
    cfg = meta["config"]
    rate = table.set_index("algorithm")["cagr_pct"].to_dict()
    fund, same = rate.get("nifty_50_etf"), rate.get("buy_hold")
    is_reference = table["kind"] == "reference"
    heading = line([h for h, _ in COLUMNS])
    out = []
    if meta["demo"]:
        out += ["*** DEMO MODE: random made-up prices. These numbers mean nothing. ***", ""]
    out += [f"PERIOD  {meta['start']} to {meta['end']}",
            f"RULES   Start with Rs {rupees(cfg['cash'])}. Decide at the close, trade at the next open. "
            f"Each trade costs {cfg['cost_rate'] * 100:g}%",
            f"STOCKS  {meta['stocks']} made-up stocks" if meta["demo"] else
            f"STOCKS  {meta['stocks']} companies, each traded only while it was in the Nifty 50", ""]
    if (~is_reference).any():
        out += ["ALGORITHMS (simplest first)", heading]
        for kind, rows in table[~is_reference].groupby("kind", sort=False):
            out += [f" {kind}"] + [row(r, fund) for _, r in rows.iterrows()]
        out.append("")
    out += ["REFERENCE LINES (no decisions made, for comparison only)", heading]
    out += [row(r, fund) for _, r in table[is_reference].iterrows()] + [""]
    summary = verdict(table[~is_reference], fund, same)
    if summary:
        out += ["RESULT", summary, ""]
    return "\n".join(out + [GUIDE])
