"""Error measures for demand forecasts. WAPE is the headline: total absolute error / total demand."""
from __future__ import annotations

import numpy as np


def wape(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(f - y).sum() / max(np.abs(y).sum(), 1e-9))


def mae(y: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(f - y).mean())


def bias(y: np.ndarray, f: np.ndarray) -> float:
    """Positive = over-forecasting (as a share of total demand)."""
    return float((f - y).sum() / max(np.abs(y).sum(), 1e-9))


def summary(y: np.ndarray, f: np.ndarray) -> dict:
    return {"wape": wape(y, f), "mae": mae(y, f), "bias": bias(y, f),
            "total_wape": wape(y.sum(axis=0), f.sum(axis=0))}   # error on the all-products total per week
