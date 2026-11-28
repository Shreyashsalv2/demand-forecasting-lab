# demand-forecasting-lab

How many of each product will an online retailer sell over the next 8 weeks? This project cleans 1,067,371 real transactions with **SQL** (DuckDB), checks the same job in **PySpark**, and compares five forecasting models: two baselines, **gradient boosting** (scikit-learn), a **PyTorch** neural network, and exponential smoothing in **R**. It uses rolling-origin backtests and turns the winner's forecasts into a formula-driven **Excel** reorder plan.

**Results page:** https://demand-forecasting-lab-nine.vercel.app · **Findings:** [`results/FINDINGS.md`](results/FINDINGS.md) · **Excel plan:** [`results/reorder_plan.xlsx`](results/reorder_plan.xlsx)

[![CI](https://github.com/Shreyashsalv2/demand-forecasting-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/Shreyashsalv2/demand-forecasting-lab/actions/workflows/ci.yml)

![Forecast vs actual](results/forecast_vs_actual.png)

## Results (top 50 products, 8 weeks ahead)
| Model | Backtest WAPE | Backtest bias | Test WAPE | Test WAPE on weekly total |
|---|---|---|---|---|
| Seasonal naive (same week last year) | 94.4% | +26% | 93.2% | 53.7% |
| Moving average (last 4 weeks) **(chosen)** | 59.1% | -5% | 57.0% | 15.3% |
| Gradient boosting | 57.2% | -21% | 54.0% | 28.5% |
| Neural network (PyTorch) | 59.7% | -26% | 54.1% | 34.7% |
| Exponential smoothing (R) | 81.5% | +6% | 71.4% | 15.6% |

- **Backtests:** 8 rolling origins (2011-01-31 to 2011-08-15). The test period (the last 8 full weeks from 2011-10-10) was used once.
- **Selection rule:** lowest backtest WAPE among models with |backtest bias| <= 10%. Gradient boosting had the lowest per-product error but ran -21% on the backtests; trained on absolute error, it aims at the typical week, which runs low when demand has occasional big spikes. So the unbiased 4-week moving average drives the stock plan.
- **Headline:** the chosen model's test error is 57.0% vs 93.2% for seasonal naive, and 15.3% on the weekly total.
- **Wholesale noise:** single products are noisy because of bulk wholesale orders. The least predictable ones need safety stock rather than a cleverer model.

## How it works
1. **Data prep** (`dflab/sql/weekly.sql`, `dflab/prep.py`). DuckDB SQL removes:
   - cancellations
   - orders later cancelled in full
   - postage, fee and adjustment codes
   - zero prices and duplicate lines

   It then aggregates to product x week. `dflab/spark_prep.py` does the same in PySpark; a test and CI check that the two tables are identical (on the full dataset in CI).
2. **Features** (`dflab/features.py`): lags, rolling means, same week last year, weeks to Christmas and the horizon. They are computed only from weeks before each forecast origin, and a test rewrites all future weeks to prove nothing leaks.
3. **Models** (`dflab/models.py`, `R/exp_smoothing.R`):
   - seasonal naive and a 4-week moving average
   - one global gradient-boosting model across products
   - a two-layer PyTorch MLP
   - Holt's exponential smoothing in base R
4. **Evaluation** (`dflab/backtest.py`): WAPE, MAE and bias, overall and per horizon, product and fold.
5. **Plan** (`dflab/excel.py`): 8-week forecasts and safety stock from backtest errors. Service level, lead time and stock on hand are input cells, and the reorder quantities are Excel formulas (tests evaluate them with pycel).

## Run it
```bash
pip install -r requirements.txt python-calamine pycel
scripts/get_data.sh data          # downloads Online Retail II from UCI, checks its SHA-256, converts to parquet
pytest -q && Rscript R/test_exp_smoothing.R
python scripts/run_pipeline.py --data data/transactions.parquet --out results --site site --spark-check --gate
python scripts/write_findings.py && python scripts/build_site.py
```
PySpark needs Java 17; the R model needs R (base packages only).

## CI
GitHub Actions does the following on every push:
- installs Python, Java and R
- downloads the dataset
- runs the Python and R tests
- runs the full pipeline, which fails if PySpark disagrees with SQL or if the chosen model doesn't beat seasonal naive on the test
- checks that the fresh run reproduces the committed results

## Data
Online Retail II, UCI Machine Learning Repository (Chen, D. 2012), CC BY 4.0. It is downloaded at run time and not stored in this repository.

## License
MIT (code).
