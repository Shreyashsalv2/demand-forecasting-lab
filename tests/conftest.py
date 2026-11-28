"""Synthetic transactions with the real file's columns and quirks: cancellations, orders later
cancelled in full, exact duplicates, non-product codes and missing customer ids."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def synthetic_transactions(weeks: int = 112, products: int = 12, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2009-11-30")                     # a Monday, like the real data
    rows, inv = [], 500000
    codes = [f"{21000 + i}" for i in range(products)] + ["84879A"]
    for w in range(weeks):
        week = start + pd.Timedelta(weeks=w)
        season = 1 + 0.8 * np.exp(-((week.isocalendar().week - 47) % 52) ** 2 / 20)   # pre-Christmas peak
        for k, code in enumerate(codes):
            lam = (4 + 2 * k) * season
            for _ in range(rng.poisson(lam)):
                inv += 1
                ts = week + pd.Timedelta(days=int(rng.integers(0, 5)), hours=int(rng.integers(8, 18)))
                rows.append([str(inv), code, f"ITEM {code}", int(rng.integers(1, 13)), ts, 2.5,
                             float(rng.integers(12000, 18000)) if rng.random() > 0.2 else np.nan, "United Kingdom"])
        inv += 1
        rows.append([str(inv), "POST", "POSTAGE", 1, week + pd.Timedelta(days=1), 18.0, 12500.0, "Germany"])
    df = pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price",
                                     "Customer ID", "Country"])
    # a big order cancelled in full later, and a partial cancellation that should not remove anything
    big = pd.DataFrame([["600001", "21000", "ITEM 21000", 5000, start + pd.Timedelta(weeks=60, days=1), 2.5, 13000.0, "UK"],
                        ["C600002", "21000", "ITEM 21000", -5000, start + pd.Timedelta(weeks=60, days=2), 2.5, 13000.0, "UK"],
                        ["600003", "21001", "ITEM 21001", 40, start + pd.Timedelta(weeks=61, days=1), 2.5, 13001.0, "UK"],
                        ["C600004", "21001", "ITEM 21001", -10, start + pd.Timedelta(weeks=61, days=2), 2.5, 13001.0, "UK"],
                        ["600005", "21002", "ITEM 21002", 5, start + pd.Timedelta(weeks=62, days=1), 0.0, 13002.0, "UK"]],
                       columns=df.columns)
    df = pd.concat([df, big, df.iloc[:25]], ignore_index=True)        # last part: exact duplicates
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


@pytest.fixture(scope="session")
def raw_df():
    return synthetic_transactions()


@pytest.fixture(scope="session")
def raw_parquet(tmp_path_factory, raw_df):
    p = tmp_path_factory.mktemp("data") / "transactions.parquet"
    raw_df.to_parquet(p, index=False)
    return p
