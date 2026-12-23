"""Day-by-day replay: decide at the close, trade at the next open."""
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Market:
    open: pd.DataFrame   # dates x tickers
    close: pd.DataFrame
    member: pd.DataFrame | None = None   # True where a stock is in the index; None = always


@dataclass
class View:
    open: np.ndarray
    close: np.ndarray
    live: bool
    member: np.ndarray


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
    member = np.ones((days, n), bool) if market.member is None else market.member.to_numpy(bool)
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
        leaving = (shares > 0) & ~member[t]  # out of the index today, so it must be sold
        if target is not None:
            target = np.where(member[t], target, 0.0)
        if executed is not None:
            executed = np.where(member[t], executed, 0.0)
        changed = target is not None and (
            executed is None or not np.allclose(target, executed) or (blocked & tradable).any())
        if t >= warmup and (changed or leaving.any()):
            total = cash + shares @ price
            delta = np.where(tradable & changed, target * total - shares * price, 0.0)
            delta[np.abs(delta) < 1e-6 * total] = 0.0
            delta[leaving] = -(shares * price)[leaving]  # at the last price if it stopped trading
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
            traded = moved != 0
            shares[traded] += moved[traded] / price[traded]
            shares[leaving] = 0.0
            min_cash = min(min_cash, cash)
            if changed:
                executed = target.copy()
                blocked = (target > 0) & ~tradable

        last_price = np.where(np.isfinite(closes[t]), closes[t], last_price)
        if t >= warmup:
            equity.append(cash + shares @ last_price)

        start = time.perf_counter()
        tomorrow = member[min(t + 1, days - 1)].copy()  # index changes are announced in advance
        weights = algo.on_day(View(opens[:t + 1], closes[:t + 1], t >= warmup - 1, tomorrow))
        seconds += time.perf_counter() - start
        if weights is not None:
            weights = np.asarray(weights, float)
            if weights.shape != (n,) or not np.isfinite(weights).all() \
                    or (weights < 0).any() or weights.sum() > 1 + 1e-9:
                raise ValueError("Weights must be one finite value >= 0 per stock, summing to <= 1")
            if (weights[~tomorrow] > 0).any():
                raise ValueError("Weights include a stock outside the index. Combine your choice with view.member")
            target = weights.copy()

    return Result(pd.Series(equity, market.close.index[warmup:]), trades, costs,
                  min_cash, seconds, algo.accuracy())
