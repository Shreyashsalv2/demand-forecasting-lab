# Findings: weekly demand for an online retailer's top products

Data: Online Retail II (UCI repository, CC BY 4.0). All numbers come from `results/metrics.json`.

## Summary
- 1,067,371 transaction lines from 2009-12-01 to 2011-12-09, in 43 countries. Cleaned in SQL to 194,850 product-weeks (PySpark gives the identical table).
- Forecast target: weekly units for the top 50 products, 8 weeks ahead.
- Model choice used 8 rolling backtests (2011-01-31 to 2011-08-15). The test period (from 2011-10-10) was used once.
- Selection rule, fixed before the test: lowest backtest WAPE among models with |backtest bias| <= 10%. Gradient boosting had the lowest backtest WAPE (57.2%) but ran -21% on the backtests; trained on absolute error it aims at the typical week, which runs low when demand has occasional big spikes, and stock bought on it would run short.
- **Chosen model: Moving average (last 4 weeks)**. Backtest WAPE 59.1%; test WAPE 57.0% vs 93.2% for the seasonal-naive baseline (38.8% lower error).
- On the weekly total across these products the error is 15.3%: individual products are noisy, but the total is much steadier, so plan capacity and warehouse staff on the total and stock per product with safety stock.

## Model comparison

| Model | Backtest WAPE | Test WAPE | Test bias | Test WAPE on weekly total |
|---|---|---|---|---|
| Seasonal naive (same week last year) | 94.4% | 93.2% | +48.8% | 53.7% |
| Moving average (last 4 weeks) | 59.1% | 57.0% | -1.6% | 15.3% |
| Gradient boosting | 57.2% | 54.0% | -25.2% | 28.5% |
| Neural network (PyTorch) | 59.7% | 54.1% | -30.0% | 34.7% |
| Exponential smoothing (R) | 81.5% | 71.4% | +2.2% | 15.6% |

WAPE = total absolute error / total units. Bias > 0 means over-forecasting.

## What we learned
- Error rises with the horizon: 58.9% one week ahead vs 62.1% eight weeks ahead (backtests, moving average (last 4 weeks)).
- Most predictable products (backtest WAPE): Jumbo Storage Bag Suki (32.9%); Regency Cakestand 3 Tier (33.3%); Lunch Bag  Black Skull. (33.8%); Charlotte Bag Suki Design (35.1%); Jumbo Bag Red Retrospot (35.9%).
- Least predictable: Boys Alphabet Iron On Patches (144.4%); Girls Alphabet Iron On Patches (125.7%); Pack Of 12 Suki Tissues (116.2%); Pack Of 12 Woodland Tissues (100.8%); Brocade Ring Purse (98.3%). These sell in bursts (large wholesale orders), so they need more safety stock or a minimum-order rule, not a better model.

## Recommendations
1. Use the moving average (last 4 weeks) forecasts for the next 8 weeks (2011-12-05 onward): 160,702 units across the 50 products.
2. Order with `reorder_plan.xlsx`: at a 95% service level and 2-week lead time, and assuming nothing on hand, it suggests 72,307 units. Enter real stock on hand in the yellow cells and the orders update.
3. Hold extra safety stock on the least predictable products, which the backtest error SDs already reflect.
4. Re-run weekly: the near weeks are the most accurate (58.9% vs 62.1% at eight weeks).
5. Override the plan for the Christmas closure: a moving average is flat, so it doesn't know the shop shuts in late December. Set those weeks to zero before ordering beyond the 2-week lead time.

## Limits
- Two years of history means only one previous year for seasonality, so the Christmas peak is learned from a single year.
- Units sold are not demand: stock-outs and wholesale bulk orders are not visible in the data.
- No prices, promotions or marketing calendar are available as inputs.
