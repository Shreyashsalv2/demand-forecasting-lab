"""Rolling-origin backtesting: the time-series version of cross-validation.

The last `HORIZON` full weeks are the test period, used once at the end. Model selection happens on
backtest folds before it: at each fold origin a model may only use weeks before that origin, and it
forecasts the next HORIZON weeks.
"""
from __future__ import annotations

import numpy as np

from . import metrics
from .features import HORIZON, Panel


def origins(T: int, n_folds: int = 8, step: int = 4, H: int = HORIZON) -> tuple[list[int], int]:
    """Fold origins (each forecast window ends before the test period) and the test origin."""
    test_origin = T - H
    last = test_origin - H
    folds = [last - step * i for i in range(n_folds)][::-1]
    if folds[0] < 61:
        raise ValueError("not enough history for the requested folds")
    return folds, test_origin


def actuals(panel: Panel, o: int, H: int = HORIZON) -> np.ndarray:
    return panel.units[:, o:o + H]


def evaluate(forecasts: dict[int, np.ndarray], panel: Panel, H: int = HORIZON) -> dict:
    """Pool every fold's errors: overall, per horizon and per product."""
    Y = np.concatenate([actuals(panel, o, H) for o in sorted(forecasts)], axis=1)
    F = np.concatenate([forecasts[o] for o in sorted(forecasts)], axis=1)
    per_h = []
    for h in range(H):
        ys = np.stack([actuals(panel, o, H)[:, h] for o in sorted(forecasts)])
        fs = np.stack([forecasts[o][:, h] for o in sorted(forecasts)])
        per_h.append(metrics.wape(ys, fs))
    per_p = [metrics.wape(Y[i], F[i]) for i in range(Y.shape[0])]
    out = metrics.summary(Y, F)
    out.update({"per_horizon_wape": per_h, "per_product_wape": per_p,
                "per_fold_wape": [metrics.wape(actuals(panel, o, H), forecasts[o]) for o in sorted(forecasts)]})
    return out


def residual_sd(forecasts: dict[int, np.ndarray], panel: Panel, H: int = HORIZON) -> np.ndarray:
    """Per-product standard deviation of weekly forecast errors on the backtests (for safety stock)."""
    E = np.concatenate([forecasts[o] - actuals(panel, o, H) for o in sorted(forecasts)], axis=1)
    return E.std(axis=1)
