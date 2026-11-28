"""Turn the product x week table into a dense panel and into supervised rows for direct multi-step forecasting.

Notation: weeks are indexed 0..T-1. A forecast made at origin `o` uses weeks < o only and predicts
weeks o, o+1, ..., o+H-1 (horizon h = 1..H). Every feature below is computed from weeks <= o-1,
so a model never sees the week it is predicting (tests check this).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

HORIZON = 8
SEASON = 52


@dataclass
class Panel:
    weeks: pd.DatetimeIndex          # length T
    products: list[str]              # length P
    units: np.ndarray                # P x T, zeros where nothing sold

    @property
    def T(self) -> int:
        return len(self.weeks)


def make_panel(weekly: pd.DataFrame, products: list[str] | None = None) -> Panel:
    start, end = weekly["week"].min(), weekly["week"].max()
    weeks = pd.date_range(start, end, freq="W-MON")
    w = weekly if products is None else weekly[weekly["stock_code"].isin(products)]
    pivot = (w.pivot_table(index="stock_code", columns="week", values="units", aggfunc="sum")
              .reindex(columns=weeks).fillna(0.0))
    if products is not None:
        pivot = pivot.reindex(products).fillna(0.0)
    return Panel(weeks, list(pivot.index), pivot.to_numpy(dtype=float))


def select_products(weekly: pd.DataFrame, cutoff: pd.Timestamp, n: int = 50, min_share_weeks: float = 0.8) -> list[str]:
    """Top-n products by units sold before `cutoff`, among those selling in at least 80% of those weeks.

    Selection only looks at data before the final test period, so it can't favour products that
    happen to be easy to forecast in the test weeks.
    """
    hist = weekly[weekly["week"] < cutoff]
    n_weeks = hist["week"].nunique()
    stats = hist.groupby("stock_code").agg(units=("units", "sum"), weeks=("week", "nunique"))
    stats = stats[stats["weeks"] >= min_share_weeks * n_weeks]
    return stats.sort_values(["units"], ascending=False).head(n).index.tolist()


FEATURES = ["lag1", "lag2", "lag3", "lag4", "mean4", "mean8", "mean13", "std8", "same_week_last_year",
            "last_year_ratio", "weeks_to_christmas", "week_of_year", "horizon"]


def _scale(y: np.ndarray, o: int) -> float:
    """Per-product scale at origin o: mean of the last 26 weeks (+1 so silent products don't divide by 0)."""
    return float(y[max(0, o - 26):o].mean()) + 1.0


def rows_at_origin(panel: Panel, o: int, horizons=range(1, HORIZON + 1)) -> pd.DataFrame:
    """Feature rows for every product and horizon, for a forecast made at origin o (uses weeks < o)."""
    if o < SEASON:
        raise ValueError("origin needs a year of history")
    recs = []
    for p, y in zip(panel.products, panel.units):
        s = _scale(y, o)
        hist = y[:o] / s
        base = {
            "product": p, "origin": o, "scale": s,
            "lag1": hist[-1], "lag2": hist[-2], "lag3": hist[-3], "lag4": hist[-4],
            "mean4": hist[-4:].mean(), "mean8": hist[-8:].mean(), "mean13": hist[-13:].mean(),
            "std8": hist[-8:].std(),
        }
        for h in horizons:
            t = o + h - 1                                  # target week
            ly = t - SEASON                                # same week last year (always < o for h <= 52)
            wk = panel.weeks[t] if t < panel.T else panel.weeks[-1] + pd.Timedelta(weeks=t - panel.T + 1)
            xmas = pd.Timestamp(year=wk.year, month=12, day=25)
            r = dict(base)
            r.update({
                "horizon": h, "target_index": t,
                "same_week_last_year": y[ly] / s,
                "last_year_ratio": (y[ly] + 1.0) / (y[max(0, ly - 4):max(ly, 1)].mean() + 1.0),
                "week_of_year": int(wk.isocalendar().week),
                "weeks_to_christmas": (xmas - wk).days / 7.0,
                "y": (y[t] / s) if t < panel.T else np.nan,
            })
            recs.append(r)
    return pd.DataFrame.from_records(recs)


def training_rows(panel: Panel, first_unknown: int, min_origin: int = SEASON) -> pd.DataFrame:
    """All (origin, horizon) rows whose target week is < first_unknown: what a model may train on
    when forecasting from origin `first_unknown`."""
    frames = []
    for o in range(min_origin, first_unknown):
        hs = [h for h in range(1, HORIZON + 1) if o + h - 1 < first_unknown]
        if hs:
            frames.append(rows_at_origin(panel, o, hs))
    return pd.concat(frames, ignore_index=True)
