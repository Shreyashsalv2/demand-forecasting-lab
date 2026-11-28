"""Full run: SQL prep (checked against PySpark), backtests for every model, one test, an 8-week plan.

    python scripts/run_pipeline.py --data data/transactions.parquet --out results --site site [--spark-check] [--gate]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dflab import backtest, excel, features, metrics, models, prep  # noqa: E402

H = features.HORIZON
MAX_BIAS = 0.10


def descriptions(path: str, codes: list[str]) -> list[str]:
    import duckdb
    d = duckdb.connect().execute(
        f"SELECT CAST(StockCode AS VARCHAR) c, mode(Description) d FROM read_parquet('{path}') "
        "WHERE Description IS NOT NULL GROUP BY 1").df().set_index("c")["d"]
    return [str(d.get(c, "")).strip().title() for c in codes]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/transactions.parquet")
    ap.add_argument("--out", default="results")
    ap.add_argument("--site", default="site")
    ap.add_argument("--products", type=int, default=50)
    ap.add_argument("--spark-check", action="store_true")
    ap.add_argument("--gate", action="store_true", help="exit 1 unless the chosen model beats seasonal naive on the test")
    a = ap.parse_args()
    out, site = Path(a.out), Path(a.site)
    out.mkdir(parents=True, exist_ok=True)
    site.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    raw = prep.raw_summary(a.data)
    weekly = prep.weekly_from_parquet(a.data)
    spark_ok = None
    if a.spark_check:
        from dflab import spark_prep
        sw = spark_prep.weekly_from_parquet(a.data)
        spark_ok = bool(sw.equals(weekly))
        print("PySpark matches SQL:", spark_ok)
        if not spark_ok:
            return 1

    last_day = pd.Timestamp(raw["last_date"]).normalize()
    partial = last_day - pd.Timedelta(days=last_day.weekday())          # Monday of the last, incomplete week
    weekly = weekly[weekly["week"] < partial]
    weeks_all = pd.date_range(weekly["week"].min(), weekly["week"].max(), freq="W-MON")   # includes closed weeks
    T = len(weeks_all)
    folds, test_o = backtest.origins(T)
    test_start = pd.Timestamp(weeks_all[test_o])
    products = features.select_products(weekly, test_start, n=a.products)
    panel = features.make_panel(weekly, products)
    assert panel.T == T
    print(f"{T} weeks, {len(products)} products, folds at {folds}, test from {test_start.date()}")

    learners = {"Seasonal naive (same week last year)": lambda o: models.seasonal_naive(panel, o),
                "Moving average (last 4 weeks)": lambda o: models.moving_average(panel, o),
                models.GradientBoosting.name: lambda o: models.GradientBoosting().forecast(panel, o),
                models.NeuralNet.name: lambda o: models.NeuralNet().forecast(panel, o)}
    r_model = models.ExpSmoothingR()
    use_r = r_model.available()

    bt, test_fc, results = {}, {}, {}
    for name, fn in learners.items():
        s = time.time()
        bt[name] = {o: fn(o) for o in folds}
        test_fc[name] = fn(test_o)
        print(f"  {name}: {time.time() - s:.1f}s")
    if use_r:
        rf = r_model.forecast_many(panel, folds + [test_o])
        bt[r_model.name] = {o: rf[o] for o in folds}
        test_fc[r_model.name] = rf[test_o]

    Ytest = backtest.actuals(panel, test_o)
    for name in bt:
        results[name] = {"backtest": backtest.evaluate(bt[name], panel), "test": metrics.summary(Ytest, test_fc[name])}
        b, t = results[name]["backtest"], results[name]["test"]
        print(f"{name:40s} backtest WAPE {b['wape']:.3f}  test WAPE {t['wape']:.3f}  test bias {t['bias']:+.3f}")

    # Chosen on backtests only: lowest WAPE among models whose backtest bias is within +-10%.
    # A model that runs 20% low would cause stock-outs even if its per-product error is lowest.
    lowest_wape = min(results, key=lambda k: results[k]["backtest"]["wape"])
    unbiased = [k for k in results if abs(results[k]["backtest"]["bias"]) <= MAX_BIAS]
    best = min(unbiased or list(results), key=lambda k: results[k]["backtest"]["wape"])
    sn = "Seasonal naive (same week last year)"
    improvement = 1 - results[best]["test"]["wape"] / results[sn]["test"]["wape"]
    print(f"best on backtests: {best}; test WAPE {results[best]['test']['wape']:.3f} vs seasonal naive "
          f"{results[sn]['test']['wape']:.3f} ({improvement:+.1%})")

    # 8-week plan from the end of the data, with the chosen model refit on everything
    future = (r_model.forecast_many(panel, [T])[T] if best == r_model.name else
              learners[best](T))
    sd = backtest.residual_sd(bt[best], panel)
    fweeks = [panel.weeks[-1] + pd.Timedelta(weeks=h) for h in range(1, H + 1)]
    desc = descriptions(a.data, products)
    plan = excel.build(out / "reorder_plan.xlsx", products, desc, [f"w/c {w.date()}" for w in fweeks],
                       future, sd, best)
    import shutil
    shutil.copy2(out / "reorder_plan.xlsx", site / "reorder_plan.xlsx")
    pd.DataFrame({"stock_code": products, "description": desc,
                  **{f"week_{h}": future[:, h - 1].round(1) for h in range(1, H + 1)},
                  "backtest_error_sd": sd.round(2)}).to_csv(out / "plan.csv", index=False)

    # plots
    names = list(results)
    fig, ax = plt.subplots(figsize=(6.4, 3.6), dpi=150)
    bw = [results[n]["backtest"]["wape"] for n in names]
    tw = [results[n]["test"]["wape"] for n in names]
    x = np.arange(len(names))
    ax.bar(x - 0.2, bw, 0.4, label="Backtests (8 folds)", color="#2a6fdb")
    ax.bar(x + 0.2, tw, 0.4, label="Test (last 8 weeks)", color="#d9822b")
    ax.set_xticks(x, [n.split(" (")[0].replace("Exponential smoothing", "Exp. smoothing") for n in names], fontsize=7.5, rotation=12)
    ax.set_ylabel("WAPE (lower is better)")
    ax.set_title("Forecast error by model", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "wape_by_model.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
    hist_w = panel.weeks[test_o - 40:test_o + H]
    ax.plot(hist_w, panel.units[:, test_o - 40:test_o + H].sum(0), color="#333", lw=1.6, label="Actual (top products)")
    for o in folds:
        ax.plot(panel.weeks[o:o + H], bt[best][o].sum(0), color="#2a6fdb", lw=1, alpha=0.6)
    ax.plot(panel.weeks[test_o:test_o + H], test_fc[best].sum(0), color="#d9822b", lw=2.2, label=f"{best} (test)")
    ax.plot(panel.weeks[test_o:test_o + H], test_fc[sn].sum(0), color="#999", lw=1.4, ls="--", label="Seasonal naive (test)")
    ax.plot([], [], color="#2a6fdb", lw=1, label="Backtest forecasts")
    ax.set_ylabel("Units per week")
    ax.set_title("Weekly units, top products: actual vs forecast", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, loc="upper left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out / "forecast_vs_actual.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.4, 3.2), dpi=150)
    for n, col in zip(names, ["#999", "#bbb", "#2a6fdb", "#d9822b", "#2e9e6a"]):
        ax.plot(range(1, H + 1), results[n]["backtest"]["per_horizon_wape"], "o-", ms=3, lw=1.6, color=col,
                label=n.split(" (")[0])
    ax.set_xlabel("Weeks ahead")
    ax.set_ylabel("Backtest WAPE")
    ax.set_title("Error grows with the forecast horizon", fontsize=10)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "wape_by_horizon.png")
    plt.close(fig)
    for f in ("wape_by_model.png", "forecast_vs_actual.png", "wape_by_horizon.png"):
        shutil.copy2(out / f, site / f)

    pw = np.array(results[best]["backtest"]["per_product_wape"])
    order = np.argsort(pw)
    m = {
        "dataset": "Online Retail II (UCI id 502)", "raw": raw, "weekly_rows": int(len(weekly)),
        "spark_matches_sql": spark_ok, "weeks": T, "first_week": str(panel.weeks[0].date()),
        "last_week": str(panel.weeks[-1].date()), "products": len(products), "horizon": H,
        "fold_origins": [str(panel.weeks[o].date()) for o in folds], "test_start": str(test_start.date()),
        "models": results, "best_model": best, "lowest_backtest_wape_model": lowest_wape,
        "selection_rule": f"lowest backtest WAPE among models with |backtest bias| <= {MAX_BIAS:.0%}", "test_improvement_vs_seasonal_naive": improvement,
        "r_available": use_r, "most_predictable": [[products[i], desc[i], float(pw[i])] for i in order[:5]],
        "least_predictable": [[products[i], desc[i], float(pw[i])] for i in order[-5:][::-1]],
        "plan_weeks": [str(w.date()) for w in fweeks], "plan_total_units": float(future.sum()),
        "plan_suggested_order_total": float(plan["suggested_order"].sum()),
        "seconds": round(time.time() - t0, 1),
    }
    (out / "metrics.json").write_text(json.dumps(m, indent=1, default=float))
    print(f"done in {m['seconds']} s")
    if a.gate and improvement <= 0:
        print("accuracy gate FAILED: chosen model does not beat seasonal naive on the test")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
