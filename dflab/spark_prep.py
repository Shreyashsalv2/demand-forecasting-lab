"""The same cleaning and weekly aggregation in PySpark (local mode), for data too big for one machine.

Tests check it returns exactly the same table as the DuckDB SQL version.
"""
from __future__ import annotations

import pandas as pd
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

PRODUCT_CODE = r"^[0-9]{5}[A-Za-z]{0,2}$"


def spark_session(app: str = "demand-forecasting-lab") -> SparkSession:
    return (SparkSession.builder.master("local[2]").appName(app)
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.ui.enabled", "false")
            .getOrCreate())


def weekly(raw: DataFrame) -> DataFrame:
    t = raw.select(
        F.col("Invoice").cast("string").alias("invoice"),
        F.col("StockCode").cast("string").alias("stock_code"),
        F.col("Description").cast("string").alias("description"),
        F.col("Quantity").cast("long").alias("quantity"),
        F.col("InvoiceDate").cast("timestamp").alias("invoice_ts"),
        F.col("Price").cast("double").alias("price"),
        F.col("Customer ID").cast("double").alias("customer_id"),
        F.col("Country").cast("string").alias("country"),
    ).distinct()
    canc = (t.where(F.col("invoice").startswith("C"))
             .select("stock_code", "customer_id", (-F.col("quantity")).alias("c_qty"), F.col("invoice_ts").alias("c_ts")))
    sales = t.where(~F.col("invoice").startswith("C") & (F.col("quantity") > 0) & (F.col("price") > 0)
                    & F.col("stock_code").rlike(PRODUCT_CODE))
    clean = sales.join(                               # drop orders that were later cancelled in full
        canc,
        (sales.stock_code == canc.stock_code) & (sales.customer_id == canc.customer_id)
        & (sales.quantity == canc.c_qty) & (canc.c_ts >= sales.invoice_ts),
        "left_anti")
    return (clean.groupBy("stock_code", F.to_date(F.date_trunc("week", "invoice_ts")).alias("week"))
                 .agg(F.sum("quantity").alias("units"),
                      F.round(F.sum(F.col("quantity") * F.col("price")), 2).alias("revenue"),
                      F.countDistinct("invoice").alias("orders"),
                      F.countDistinct("customer_id").alias("customers"))
                 .orderBy("stock_code", "week"))


def weekly_from_parquet(path: str, spark: SparkSession | None = None) -> pd.DataFrame:
    spark = spark or spark_session()
    out = weekly(spark.read.parquet(path)).toPandas()
    out["week"] = pd.to_datetime(out["week"]).astype("datetime64[ns]")
    for c in ("units", "orders", "customers"):
        out[c] = out[c].astype("int64")
    out["revenue"] = out["revenue"].astype(float).round(2)
    return out.sort_values(["stock_code", "week"]).reset_index(drop=True)
