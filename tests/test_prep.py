import shutil

import pandas as pd
import pytest

from dflab import prep


@pytest.fixture(scope="module")
def weekly(raw_parquet):
    return prep.weekly_from_parquet(raw_parquet)


def week_of(ts):
    ts = pd.Timestamp(ts)
    return (ts - pd.Timedelta(days=ts.weekday())).normalize()


def units(weekly, code, ts):
    r = weekly[(weekly.stock_code == code) & (weekly.week == week_of(ts))]
    return int(r.units.sum())


def test_order_cancelled_in_full_is_removed(raw_df, weekly):
    big = raw_df[raw_df.Invoice == "600001"].iloc[0]
    normal = raw_df[(raw_df.StockCode == "21000") & (raw_df.Invoice.str.match(r"^\d+$"))
                    & (raw_df.InvoiceDate.map(week_of) == week_of(big.InvoiceDate)) & (raw_df.Quantity < 100)]
    assert units(weekly, "21000", big.InvoiceDate) == normal.drop_duplicates().Quantity.sum()


def test_partial_cancellation_keeps_the_order(raw_df, weekly):
    o = raw_df[raw_df.Invoice == "600003"].iloc[0]
    assert units(weekly, "21001", o.InvoiceDate) >= 40


def test_non_products_zero_price_and_duplicates(raw_df, weekly):
    assert "POST" not in set(weekly.stock_code)
    assert "84879A" in set(weekly.stock_code)                       # letter-suffixed product codes stay
    sales = raw_df[~raw_df.Invoice.str.startswith("C") & (raw_df.StockCode != "POST") & (raw_df.Price > 0)
                   & (raw_df.Invoice != "600001")].drop_duplicates()
    assert weekly.units.sum() == sales.Quantity.sum()


def test_weeks_start_on_monday(weekly):
    assert (weekly.week.dt.weekday == 0).all()


def test_raw_summary(raw_parquet, raw_df):
    s = prep.raw_summary(raw_parquet)
    assert s["rows"] == len(raw_df) and s["duplicate_rows"] == 25 and s["cancellation_lines"] == 2


@pytest.mark.skipif(shutil.which("java") is None, reason="PySpark needs Java")
def test_pyspark_matches_sql(raw_parquet, weekly):
    from dflab import spark_prep
    assert spark_prep.weekly_from_parquet(str(raw_parquet)).equals(weekly)
