import numpy as np


def score(equity, risk_free_rate=0.0):
    daily = equity.pct_change().dropna()
    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1 / 365.25)
    growth = equity.iloc[-1] / equity.iloc[0]
    excess = daily - risk_free_rate / 252
    std = excess.std()
    return {
        "return_pct": (growth - 1) * 100,
        "cagr_pct": (growth ** (1 / years) - 1) * 100 if years >= 1 else float("nan"),
        "sharpe": float(excess.mean() / std * np.sqrt(252)) if std > 0 else 0.0,
        "max_drop_pct": float((equity / equity.cummax() - 1).min() * 100),
    }
