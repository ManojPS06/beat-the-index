"""Fixed-rule strategies: their settings never change during the replay."""
import numpy as np

from bench.algorithm import Algorithm, equal_weight


class BuyHold(Algorithm):
    """Split money equally across the index, then only trade when its members change."""
    name, title = "buy_hold", "No algorithm (same companies)"
    kind, level = "reference", 0
    members = None

    def on_day(self, view):
        if view.live and not np.array_equal(self.members, view.member):
            self.members = view.member
            return equal_weight(np.isfinite(view.close[-1]) & view.member)


class MovingAverageCrossover(Algorithm):
    name, title = "ma_crossover", "Moving average crossover"
    kind, level = "Fixed rules", 1
    fast, slow = 50, 200

    def on_day(self, view):
        c = view.close
        if len(c) < self.slow:
            return None
        return equal_weight((c[-self.fast:].mean(0) > c[-self.slow:].mean(0)) & view.member)


class Momentum(Algorithm):
    """Every month, hold the 10 best performers of the last six months."""
    name, title = "momentum", "Momentum"
    kind, level = "Fixed rules", 2
    lookback, every, top = 126, 21, 10
    wait = 0

    def on_day(self, view):
        c = view.close
        if not view.live or len(c) <= self.lookback:
            return None
        if self.wait > 0:
            self.wait -= 1
            return None
        self.wait = self.every - 1
        ret = np.where(view.member, c[-1] / c[-1 - self.lookback] - 1, np.nan)
        order = np.argsort(np.where(np.isfinite(ret), -ret, np.inf))[:self.top]
        mask = np.zeros(len(ret), bool)
        mask[order] = np.isfinite(ret[order])
        return equal_weight(mask)


class MeanReversion(Algorithm):
    """Buy a stock well below its 20-day average, sell when it recovers."""
    name, title = "mean_reversion", "Mean reversion"
    kind, level = "Fixed rules", 3
    window, entry = 20, -1.5
    held = None

    def on_day(self, view):
        c = view.close
        if len(c) < self.window:
            return None
        w = c[-self.window:]
        with np.errstate(invalid="ignore", divide="ignore"):
            z = (c[-1] - w.mean(0)) / w.std(0)
        if self.held is None:
            self.held = np.zeros(c.shape[1], bool)
        self.held = (self.held & (z < 0)) | (z < self.entry)
        self.held &= view.member
        return equal_weight(self.held)
