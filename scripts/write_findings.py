"""Write results/FINDINGS.md (numbers from results/metrics.json).   python scripts/write_findings.py"""
from __future__ import annotations

import json
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    m = json.loads((RES / "metrics.json").read_text())
    r, best, M = m["raw"], m["best_model"], m["models"]
    sn = "Seasonal naive (same week last year)"
    b = M[best]
    L = ["# Findings: weekly demand for an online retailer's top products", "",
         "Data: Online Retail II (UCI repository, CC BY 4.0). All numbers come from `results/metrics.json`.", "",
         "## Summary",
         f"- {r['rows']:,} transaction lines from {r['first_date'][:10]} to {r['last_date'][:10]}, in {r['countries']} countries. "
         f"Cleaned in SQL to {m['weekly_rows']:,} product-weeks" + (" (PySpark gives the identical table)." if m["spark_matches_sql"] else "."),
         f"- Forecast target: weekly units for the top {m['products']} products, {m['horizon']} weeks ahead.",
         f"- Model choice used {len(m['fold_origins'])} rolling backtests ({m['fold_origins'][0]} to {m['fold_origins'][-1]}). "
         f"The test period (from {m['test_start']}) was used once.",
         f"- Selection rule, fixed before the test: {m['selection_rule']}. " + (
             f"{m['lowest_backtest_wape_model']} had the lowest backtest WAPE ({pct(M[m['lowest_backtest_wape_model']]['backtest']['wape'])}) "
             f"but ran {M[m['lowest_backtest_wape_model']]['backtest']['bias']:+.0%} on the backtests; trained on absolute error it aims at the "
             "typical week, which runs low when demand has occasional big spikes, and stock bought on it would run short."
             if m['lowest_backtest_wape_model'] != best else ""),
         f"- **Chosen model: {best}**. Backtest WAPE {pct(b['backtest']['wape'])}; test WAPE {pct(b['test']['wape'])} "
         f"vs {pct(M[sn]['test']['wape'])} for the seasonal-naive baseline ({m['test_improvement_vs_seasonal_naive']:.1%} lower error).",
         f"- On the weekly total across these products the error is {pct(b['test']['total_wape'])}: individual products are noisy, "
         "but the total is much steadier, so plan capacity and warehouse staff on the total and stock per product with safety stock.",
         "", "## Model comparison", "",
         "| Model | Backtest WAPE | Test WAPE | Test bias | Test WAPE on weekly total |", "|---|---|---|---|---|"]
    for n, v in M.items():
        L.append(f"| {n} | {pct(v['backtest']['wape'])} | {pct(v['test']['wape'])} | {v['test']['bias']:+.1%} | {pct(v['test']['total_wape'])} |")
    ph = b["backtest"]["per_horizon_wape"]
    L += ["", "WAPE = total absolute error / total units. Bias > 0 means over-forecasting.", "",
          "## What we learned",
          f"- Error rises with the horizon: {pct(ph[0])} one week ahead vs {pct(ph[-1])} eight weeks ahead (backtests, {best.lower()}).",
          "- Most predictable products (backtest WAPE): " + "; ".join(f"{d or c} ({pct(w)})" for c, d, w in m["most_predictable"]) + ".",
          "- Least predictable: " + "; ".join(f"{d or c} ({pct(w)})" for c, d, w in m["least_predictable"]) +
          ". These sell in bursts (large wholesale orders), so they need more safety stock or a minimum-order rule, not a better model.",
          "", "## Recommendations",
          f"1. Use the {best.lower()} forecasts for the next 8 weeks ({m['plan_weeks'][0]} onward): {m['plan_total_units']:,.0f} units across the {m['products']} products.",
          f"2. Order with `reorder_plan.xlsx`: at a 95% service level and 2-week lead time, and assuming nothing on hand, it suggests "
          f"{m['plan_suggested_order_total']:,.0f} units. Enter real stock on hand in the yellow cells and the orders update.",
          "3. Hold extra safety stock on the least predictable products, which the backtest error SDs already reflect.",
          f"4. Re-run weekly: the near weeks are the most accurate ({pct(ph[0])} vs {pct(ph[-1])} at eight weeks).",
          "5. Override the plan for the Christmas closure: a moving average is flat, so it doesn't know the shop shuts in late December. "
          "Set those weeks to zero before ordering beyond the 2-week lead time.",
          "", "## Limits",
          "- Two years of history means only one previous year for seasonality, so the Christmas peak is learned from a single year.",
          "- Units sold are not demand: stock-outs and wholesale bulk orders are not visible in the data.",
          "- No prices, promotions or marketing calendar are available as inputs."]
    (RES / "FINDINGS.md").write_text("\n".join(L) + "\n")
    print(RES / "FINDINGS.md")


if __name__ == "__main__":
    main()
