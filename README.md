# demand-forecasting-lab

**Work in progress.** Weekly demand forecasts for an online retailer's top products, from 1M+ real transactions (UCI Online Retail II, CC BY 4.0).

## Done so far
- `dflab/sql/weekly.sql` + `dflab/prep.py`: cleaning and product x week aggregation in SQL (DuckDB). It removes cancellations, orders later cancelled in full, non-product codes (postage, fees, adjustments) and duplicate lines.
- `dflab/spark_prep.py`: the same cleaning and aggregation in PySpark.
- `dflab/features.py`: dense product x week panel; scale-free features for direct multi-step forecasting (8 weeks ahead), using only weeks before each forecast origin.
- `dflab/models.py`: seasonal naive, moving average, gradient boosting (scikit-learn), a PyTorch MLP, and a wrapper for an R exponential-smoothing script.

## Next
R script, rolling-origin backtests and metrics, the Excel reorder workbook, findings, tests, CI with data download, and a results page.
