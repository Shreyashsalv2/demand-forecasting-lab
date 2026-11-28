"""Data preparation: raw transactions -> clean product x week table (DuckDB SQL)."""
from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

SQL = (Path(__file__).parent / "sql" / "weekly.sql").read_text()
RAW_COLUMNS = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def weekly_from_df(raw: pd.DataFrame) -> pd.DataFrame:
    con = duckdb.connect()
    con.register("raw", raw[RAW_COLUMNS])
    out = con.execute(SQL).df()
    con.close()
    return _tidy(out)


def weekly_from_parquet(path: str | Path) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{Path(path).as_posix()}')")
    out = con.execute(SQL).df()
    con.close()
    return _tidy(out)


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df["week"] = pd.to_datetime(df["week"]).astype("datetime64[ns]")
    for c in ("units", "orders", "customers"):
        df[c] = df[c].astype("int64")
    df["revenue"] = df["revenue"].astype(float).round(2)
    return df.sort_values(["stock_code", "week"]).reset_index(drop=True)


def raw_summary(path: str | Path) -> dict:
    """Counts behind each cleaning rule, for the findings report."""
    con = duckdb.connect()
    con.execute(f"CREATE VIEW raw AS SELECT * FROM read_parquet('{Path(path).as_posix()}')")
    q = lambda s: con.execute(s).fetchone()[0]  # noqa: E731
    out = {
        "rows": q("SELECT COUNT(*) FROM raw"),
        "duplicate_rows": q("SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM raw)) FROM raw"),
        "cancellation_lines": q("SELECT COUNT(*) FROM raw WHERE CAST(Invoice AS VARCHAR) LIKE 'C%'"),
        "non_product_lines": q("SELECT COUNT(*) FROM raw WHERE NOT regexp_matches(CAST(StockCode AS VARCHAR), '^[0-9]{5}[A-Za-z]{0,2}$')"),
        "missing_customer_lines": q('SELECT COUNT(*) FROM raw WHERE "Customer ID" IS NULL'),
        "first_date": str(q("SELECT MIN(InvoiceDate) FROM raw")),
        "last_date": str(q("SELECT MAX(InvoiceDate) FROM raw")),
        "countries": q("SELECT COUNT(DISTINCT Country) FROM raw"),
    }
    con.close()
    return out
