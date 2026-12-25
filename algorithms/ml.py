"""Learning strategies. Each day's features use only prices up to that day."""
import numpy as np
from sklearn.linear_model import SGDClassifier
from xgboost import XGBClassifier

from bench.algorithm import Algorithm, equal_weight


def features(close):
    """(stocks, 5): 1/5/20-day return, 20-day volatility, gap to 20-day average."""
    w = close[-21:]
    daily = w[1:] / w[:-1] - 1
    f = np.column_stack([
        daily[-1] / 0.02,
        (w[-1] / w[-6] - 1) / 0.04,
        (w[-1] / w[0] - 1) / 0.08,
        daily.std(0) / 0.02,
        (w[-1] / w[1:].mean(0) - 1) / 0.04,
    ])
    return np.clip(f, -5, 5)


class Predictor(Algorithm):
    """Predicts P(stock closes higher tomorrow); holds those above the threshold."""
    threshold = 0.52
    kind = "Machine learning"

    def __init__(self):
        self.prev = None      # yesterday's features
        self.guess = None     # yesterday's prediction
        self.hits = self.total = 0

    def learn(self, x, y):
        raise NotImplementedError

    def predict(self, x):
        """Return probabilities, or None if not trained yet."""
        raise NotImplementedError

    def on_day(self, view):
        c = view.close
        if len(c) < 21:
            return None
        x = features(c)
        x[~view.member] = np.nan  # learn from and predict index members only
        usable = np.isfinite(x).all(1)
        if self.prev is not None:
            move = c[-1] / c[-2] - 1
            known = np.isfinite(self.prev).all(1) & np.isfinite(move)
            if self.guess is not None:
                scored = known & np.isfinite(self.guess)
                self.hits += int(((self.guess[scored] > 0.5) == (move[scored] > 0)).sum())
                self.total += int(scored.sum())
            self.learn(self.prev[known], (move[known] > 0).astype(int))
        self.prev = x
        p = self.predict(x[usable]) if usable.any() else None
        if p is None:
            self.guess = None
            return None
        prob = np.full(len(usable), np.nan)
        prob[usable] = p
        self.guess = prob if view.live else None
        return equal_weight(np.nan_to_num(prob) > self.threshold)

    def accuracy(self):
        return 100 * self.hits / self.total if self.total else None


class OnlineLogistic(Predictor):
    """Updates a little from every new day."""
    name, title, level = "online_logistic", "Logistic regression", 4

    def __init__(self):
        super().__init__()
        self.model = SGDClassifier(loss="log_loss", alpha=0.01, random_state=0)
        self.seen = 0

    def learn(self, x, y):
        if len(y):
            self.model.partial_fit(x, y, classes=[0, 1])
            self.seen += len(y)

    def predict(self, x):
        return self.model.predict_proba(x)[:, 1] if self.seen else None


class XGBoost(Predictor):
    """Retrains every quarter on everything seen so far."""
    name, title, level = "xgboost", "XGBoost", 5
    retrain_every, min_days = 63, 100

    def __init__(self):
        super().__init__()
        self.xs, self.ys, self.model = [], [], None

    def learn(self, x, y):
        self.xs.append(x)
        self.ys.append(y)
        n = len(self.ys)
        if n >= self.min_days and (n - self.min_days) % self.retrain_every == 0:
            self.model = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.03,
                                       subsample=0.8, random_state=0, n_jobs=2)
            self.model.fit(np.vstack(self.xs), np.concatenate(self.ys))

    def predict(self, x):
        return None if self.model is None else self.model.predict_proba(x)[:, 1]
