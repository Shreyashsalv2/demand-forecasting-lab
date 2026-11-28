"""Forecasting models. Each returns a P x H array of unit forecasts for origin o.

- Seasonal naive: same week last year.
- Moving average: mean of the last 4 weeks.
- Gradient boosting (scikit-learn): one global model across products on scale-free features.
- Neural network (PyTorch): a small MLP on the same features.
- Exponential smoothing (R): HoltWinters in base R, run as a separate process (scripts/exp_smoothing.R).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .features import FEATURES, HORIZON, SEASON, Panel, rows_at_origin, training_rows

R_SCRIPT = Path(__file__).resolve().parents[1] / "R" / "exp_smoothing.R"


def seasonal_naive(panel: Panel, o: int, H: int = HORIZON) -> np.ndarray:
    return np.stack([panel.units[:, o + h - 1 - SEASON] for h in range(1, H + 1)], axis=1)


def moving_average(panel: Panel, o: int, H: int = HORIZON, k: int = 4) -> np.ndarray:
    m = panel.units[:, o - k:o].mean(axis=1)
    return np.repeat(m[:, None], H, axis=1)


def _to_matrix(panel: Panel, rows: pd.DataFrame, pred_scaled: np.ndarray, H: int) -> np.ndarray:
    out = np.zeros((len(panel.products), H))
    idx = {p: i for i, p in enumerate(panel.products)}
    for (p, h, s), v in zip(rows[["product", "horizon", "scale"]].itertuples(index=False), pred_scaled):
        out[idx[p], h - 1] = max(0.0, v * s)
    return out


class GradientBoosting:
    name = "Gradient boosting"

    def __init__(self, seed: int = 0):
        self.seed = seed

    def forecast(self, panel: Panel, o: int, H: int = HORIZON) -> np.ndarray:
        tr = training_rows(panel, o)
        m = HistGradientBoostingRegressor(loss="absolute_error", learning_rate=0.05, max_iter=300,
                                          max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
                                          random_state=self.seed)
        m.fit(tr[FEATURES], tr["y"])
        te = rows_at_origin(panel, o, range(1, H + 1))
        return _to_matrix(panel, te, m.predict(te[FEATURES]), H)


class NeuralNet:
    """Two-layer MLP in PyTorch, trained with L1 loss (the error measure we report is absolute)."""
    name = "Neural network (PyTorch)"

    def __init__(self, seed: int = 0, epochs: int = 60, hidden: int = 64):
        self.seed, self.epochs, self.hidden = seed, epochs, hidden

    def forecast(self, panel: Panel, o: int, H: int = HORIZON) -> np.ndarray:
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(1)
        tr = training_rows(panel, o)
        te = rows_at_origin(panel, o, range(1, H + 1))
        X = tr[FEATURES].to_numpy(np.float32)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Xt = torch.tensor((X - mu) / sd)
        yt = torch.tensor(tr["y"].to_numpy(np.float32))[:, None]
        net = nn.Sequential(nn.Linear(X.shape[1], self.hidden), nn.ReLU(),
                            nn.Linear(self.hidden, self.hidden), nn.ReLU(), nn.Linear(self.hidden, 1))
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g)
            for i in range(0, len(Xt), 256):
                b = perm[i:i + 256]
                opt.zero_grad()
                loss = nn.functional.l1_loss(net(Xt[b]), yt[b])
                loss.backward()
                opt.step()
        with torch.no_grad():
            p = net(torch.tensor((te[FEATURES].to_numpy(np.float32) - mu) / sd)).numpy().ravel()
        return _to_matrix(panel, te, p, H)


class ExpSmoothingR:
    """Holt-Winters exponential smoothing from base R (level + trend; a year of history is too
    short for a stable seasonal fit at most origins)."""
    name = "Exponential smoothing (R)"

    @staticmethod
    def available() -> bool:
        return shutil.which("Rscript") is not None

    def forecast_many(self, panel: Panel, origins: list[int], H: int = HORIZON) -> dict[int, np.ndarray]:
        with tempfile.TemporaryDirectory() as d:
            inp, out = Path(d) / "in.json", Path(d) / "out.csv"
            inp.write_text(json.dumps({"units": panel.units.tolist(), "origins": [int(o) for o in origins], "horizon": H}))
            subprocess.run(["Rscript", str(R_SCRIPT), str(inp), str(out)], check=True, capture_output=True, text=True)
            df = pd.read_csv(out)
        res = {}
        for o in origins:
            sub = df[df["origin"] == o].sort_values(["product", "horizon"])
            res[o] = np.clip(sub["forecast"].to_numpy().reshape(len(panel.products), H), 0, None)
        return res

    def forecast(self, panel: Panel, o: int, H: int = HORIZON) -> np.ndarray:
        return self.forecast_many(panel, [o], H)[o]
