"""Build the static results page (site/index.html) from results/.   python scripts/build_site.py"""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES, SITE = ROOT / "results", ROOT / "site"
REPO = "https://github.com/Shreyashsalv2/demand-forecasting-lab"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    m = json.loads((RES / "metrics.json").read_text())
    SITE.mkdir(exist_ok=True)
    for f in ("wape_by_model.png", "forecast_vs_actual.png", "wape_by_horizon.png", "reorder_plan.xlsx"):
        shutil.copy2(RES / f, SITE / f)
    best, M, r = m["best_model"], m["models"], m["raw"]
    sn = "Seasonal naive (same week last year)"
    b = M[best]
    cards = [(pct(b["test"]["wape"]), "Test WAPE", f"{best.lower()}; seasonal naive scores {pct(M[sn]['test']['wape'])}"),
             (pct(b["test"]["total_wape"]), "Error on the weekly total", f"top {m['products']} products combined, test period"),
             (f"{r['rows']:,}", "Transactions cleaned", "in SQL (DuckDB); PySpark gives the identical weekly table" if m["spark_matches_sql"] else "in SQL (DuckDB)"),
             (str(len(m["fold_origins"])), "Rolling backtests", "time-series cross-validation; the test period is used once")]
    card_html = "".join(f"<div class='stat'><b>{a}</b><span>{h}</span><small>{html.escape(c)}</small></div>" for a, h, c in cards)
    rows = "".join(f"<tr><td>{html.escape(n)}{' ✓' if n == best else ''}</td><td>{pct(v['backtest']['wape'])}</td><td>{pct(v['test']['wape'])}</td>"
                   f"<td>{v['test']['bias']:+.1%}</td><td>{pct(v['test']['total_wape'])}</td></tr>" for n, v in M.items())
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>demand-forecasting-lab · weekly demand forecasts · Shreyash Singh Salv</title>
<meta name="description" content="Weekly demand forecasts for an online retailer's top {m['products']} products from {r['rows']:,} transactions: SQL and PySpark prep, baseline vs gradient boosting vs PyTorch vs R, rolling backtests and an Excel reorder plan.">
<style>
:root{{--b:#3B2F63;--b2:#5B4B9A;--l:#F2F0F9;--t:#1B1B1B;--m:#5c6670}}*{{box-sizing:border-box}}
body{{margin:0;font-family:system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--t);line-height:1.55}}
header{{background:var(--b);color:#fff;padding:52px 20px 40px}}.w{{max-width:1000px;margin:0 auto;padding:0 20px}}
h1{{font-size:clamp(28px,4.2vw,42px);line-height:1.15;margin:0 0 12px}}h2{{color:var(--b);font-size:24px;margin:0 0 14px}}
header p{{color:#DDD7F2;font-size:18px;max-width:800px;margin:0 0 20px}}.btns a{{display:inline-block;margin:6px 10px 0 0;padding:10px 16px;border-radius:8px;background:#fff;color:var(--b);font-weight:700;text-decoration:none}}
section{{padding:36px 0;border-bottom:1px solid #e6e3ef}}.stats{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px}}
.stat{{background:var(--l);border-radius:12px;padding:16px}}.stat b{{display:block;font-size:30px;color:var(--b)}}.stat span{{display:block;font-weight:700}}.stat small{{color:var(--m)}}
img{{max-width:100%;height:auto;border-radius:8px;border:1px solid #e3e0ec}}.muted{{color:var(--m);font-size:14px}}
.two{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:22px;align-items:start}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{text-align:left;padding:7px 8px;border-bottom:1px solid #e6e3ef}}th{{background:var(--l)}}
.scroll{{overflow-x:auto}}code{{background:var(--l);padding:1px 5px;border-radius:4px}}a{{color:var(--b2)}}ol li,ul li{{margin:6px 0}}
footer{{padding:28px 0 46px;color:var(--m);font-size:14px}}
</style></head><body>
<header><div class="w"><h1>How many of each product will sell in the next 8 weeks?</h1>
<p>Weekly demand forecasts for an online retailer's top {m['products']} products, built from {r['rows']:,} real transactions. Five models compete on {len(m['fold_origins'])} rolling backtests, the winner is tested once, and its forecasts feed an Excel reorder plan.</p>
<div class="btns"><a href="reorder_plan.xlsx">Download the Excel plan</a><a href="{REPO}" target="_blank" rel="noopener">Code on GitHub ↗</a><a href="{REPO}/blob/main/results/FINDINGS.md" target="_blank" rel="noopener">Findings ↗</a></div></div></header>
<main class="w">
<section><h2>Results</h2><div class="stats">{card_html}</div>
<p class="muted">WAPE = total absolute error / total units sold (lower is better). Test period: the last {m['horizon']} full weeks from {m['test_start']}.</p></section>
<section><h2>Model comparison</h2><div class="scroll"><table><tr><th>Model</th><th>Backtest WAPE</th><th>Test WAPE</th><th>Test bias</th><th>WAPE on weekly total</th></tr>{rows}</table></div>
<p class="muted">✓ = chosen before the test period by the rule: {html.escape(m['selection_rule'])}. Learned models trained on absolute error ran low on the backtests (see bias), so the unbiased model was picked for stocking.</p>
<div class="two" style="margin-top:16px"><img src="wape_by_model.png" alt="WAPE for each model on backtests and on the test period"><img src="wape_by_horizon.png" alt="Backtest WAPE by weeks ahead for each model"></div></section>
<section><h2>Forecast vs actual</h2><img src="forecast_vs_actual.png" alt="Weekly units for the top products: actual sales, backtest forecasts and the test-period forecast"></section>
<section class="two"><div><h2>How it works</h2><ol>
<li><b>Clean in SQL</b> (DuckDB): drop cancellations, orders later cancelled in full, postage/fee/adjustment codes, zero prices and duplicate lines; aggregate to product × week. The same job in <b>PySpark</b> is tested to give the identical table.</li>
<li><b>Features</b> from weeks before each forecast origin only: recent lags and averages, same week last year, weeks to Christmas, horizon.</li>
<li><b>Models</b>: seasonal naive and 4-week moving average (baselines), gradient boosting (scikit-learn), a small neural network (PyTorch) and exponential smoothing in <b>R</b>.</li>
<li><b>Backtest</b> on rolling origins (time-series cross-validation); pick the lowest WAPE; test once.</li>
<li><b>Plan</b>: an 8-week forecast from the end of the data, plus safety stock from backtest errors, in a formula-driven Excel workbook.</li></ol></div>
<div><h2>Recommendations</h2><ul>
<li>Plan capacity on the weekly total ({pct(b['test']['total_wape'])} error) and stock each product with safety stock.</li>
<li>Re-forecast weekly: error grows from {pct(b['backtest']['per_horizon_wape'][0])} one week ahead to {pct(b['backtest']['per_horizon_wape'][-1])} at eight weeks.</li>
<li>Bursty wholesale products need a minimum-order or safety-stock rule rather than a better model.</li></ul>
<p class="muted">Limits: two years of history (one prior Christmas), units sold rather than true demand (stock-outs aren't visible), no price or promotion data.</p></div></section>
</main>
<footer class="w">Built by Shreyash Singh Salv · <a href="https://github.com/Shreyashsalv2" target="_blank" rel="noopener">github.com/Shreyashsalv2</a> · Data: Online Retail II, UCI Machine Learning Repository, CC BY 4.0</footer>
</body></html>
"""
    (SITE / "index.html").write_text(page)
    print(SITE / "index.html")


if __name__ == "__main__":
    main()
