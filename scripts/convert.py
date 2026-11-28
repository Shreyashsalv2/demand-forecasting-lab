"""Convert the Online Retail II workbook (two yearly sheets) to one parquet file."""
import sys

import pandas as pd

src, dst = sys.argv[1], sys.argv[2]
sheets = pd.read_excel(src, sheet_name=None, engine="calamine")
df = pd.concat(sheets.values(), ignore_index=True)
df["Invoice"] = df["Invoice"].astype(str)
df["StockCode"] = df["StockCode"].astype(str)
df["Description"] = df["Description"].astype("string")
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce")
df.to_parquet(dst, index=False)
print(f"{len(df):,} rows from {len(sheets)} sheets -> {dst}")
