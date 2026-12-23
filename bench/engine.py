"""Day-by-day replay: decide at the close, trade at the next open."""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Market:
    open: pd.DataFrame   # dates x tickers
    close: pd.DataFrame


@dataclass
class View:
    open: np.ndarray
    close: np.ndarray
    live: bool


@dataclass
class Result:
    equity: pd.Series
    trades: int
    costs: float
    min_cash: float
    seconds: float
    accuracy: float | None


def run(algo, market, cash=1_000_000, cost_rate=0.001, warmup=252):
    opens = market.open.to_numpy(float, copy=True)
    closes = market.close.to_numpy(float, copy=True)
    opens.flags.writeable = closes.flags.writeable = False
    days, n = closes.shape
    if days <= warmup:
        raise ValueError(f"Need more than {warmup} days of data, got {days}")

    shares = np.zeros(n)
    last_price = np.zeros(n)
    target = executed = None
    blocked = np.zeros(n, bool)  # wanted but had no price
    equity, trades, costs, min_cash, seconds = [], 0, 0.0, cash, 0.0

    for t in range(days):
        price = np.where(np.isfinite(opens[t]), opens[t], last_price)
        tradable = np.isfinite(opens[t]) & (opens[t] > 0)
        changed = target is not None and (
            executed is None or not np.allclose(target, executed) or (blocked & tradable).any())
        if t >= warmup and changed:
            total = cash + shares @ price
            delta = np.where(tradable, target * total - shares * price, 0.0)
            delta[np.abs(delta) < 1e-6 * total] = 0.0
            sells = np.minimum(delta, 0.0)
            buys = np.maximum(delta, 0.0)
            cash += -sells.sum() * (1 - cost_rate)
            need = buys.sum() * (1 + cost_rate)
            if need > cash:
                buys *= cash / need
            cash -= buys.sum() * (1 + cost_rate)
            moved = sells + buys
            costs += np.abs(moved).sum() * cost_rate
            trades += int(np.count_nonzero(moved))
            shares[tradable] += moved[tradable] / opens[t][tradable]
            min_cash = min(min_cash, cash)
            executed = target.copy()
            blocked = (target > 0) & ~tradable

        last_price = np.where(np.isfinite(closes[t]), closes[t], last_price)
        if t >= warmup:
            equity.append(cash + shares @ last_price)

        start = time.perf_counter()
        weights = algo.on_day(View(opens[:t + 1], closes[:t + 1], t >= warmup - 1))
        seconds += time.perf_counter() - start
        if weights is not None:
            weights = np.asarray(weights, float)
            if weights.shape != (n,) or not np.isfinite(weights).all() \
                    or (weights < 0).any() or weights.sum() > 1 + 1e-9:
                raise ValueError("Weights must be one finite value >= 0 per stock, summing to <= 1")
            target = weights.copy()

    return Result(pd.Series(equity, market.close.index[warmup:]), trades, costs,
                  min_cash, seconds, algo.accuracy())
