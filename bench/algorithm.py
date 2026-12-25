"""Base class and registry. To add an algorithm, drop a file in algorithms/."""
import numpy as np

_REGISTRY = {}


class Algorithm:
    name = None   # set a name to register the class; also used after --algo
    title = None  # shown in the results; defaults to name
    kind = "Other"  # heading it is listed under in the results
    level = 99    # complexity, simplest first

    def __init_subclass__(cls, **kw):
        super().__init_subclass__(**kw)
        if cls.__dict__.get("name"):
            _REGISTRY[cls.name] = cls

    def on_day(self, view):
        """Called after each day's close.

        view.close / view.open : arrays (days so far, stocks), past only
        view.member            : True for stocks in the index at the next open; only these may be held
        view.live              : True once decisions start to count
        Return portfolio weights (one per stock, >= 0, sum <= 1),
        or None to leave the portfolio as it is.
        """
        raise NotImplementedError

    def accuracy(self):
        return None  # only predictive algorithms report this


def equal_weight(mask):
    mask = np.asarray(mask, float)
    n = mask.sum()
    return mask / n if n else mask


def registry():
    return dict(_REGISTRY)


def create(name):
    if name not in _REGISTRY:
        raise KeyError(f"Unknown algorithm '{name}'. Choose from: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name]()
