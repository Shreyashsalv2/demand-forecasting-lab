"""Excel reorder plan: forecasts in, reorder quantities out, all driven by formulas so a planner can
change the service level, lead time or stock on hand and see the order quantities update."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

Z_TABLE = [(0.80, 0.8416), (0.90, 1.2816), (0.95, 1.6449), (0.98, 2.0537), (0.99, 2.3263)]
FONT = "Arial"
INPUT = PatternFill("solid", fgColor="FFFF00")
HEAD = PatternFill("solid", fgColor="DCE6F1")
BLUE, BLACK, GREEN = "0000FF", "000000", "008000"
THIN = Border(bottom=Side(style="thin", color="999999"))


def _f(color=BLACK, bold=False):
    return Font(name=FONT, color=color, bold=bold)


def build(path: str | Path, codes: list[str], descriptions: list[str], week_labels: list[str],
          forecast: np.ndarray, error_sd: np.ndarray, model_name: str, service_level: float = 0.95,
          lead_time: int = 2) -> dict:
    """Write the workbook; return the Python-computed plan for the default inputs (tests compare the two)."""
    P, H = forecast.shape
    wb = Workbook()
    inp = wb.active
    inp.title = "Inputs"
    inp["A1"], inp["B1"] = "Service level", service_level
    inp["A2"], inp["B2"] = "Lead time (weeks, 1-8)", lead_time
    inp["A3"], inp["B3"] = "Safety factor z", "=VLOOKUP(B1,'Z table'!$A$2:$B$6,2,FALSE)"
    inp["A5"] = (f"Forecasts: {model_name}, chosen on rolling-origin backtests. Safety stock = z x backtest error SD "
                 "x SQRT(lead time). Yellow cells are inputs; service level must be one of the values in 'Z table'.")
    inp["A6"] = "Data: Online Retail II, UCI Machine Learning Repository (CC BY 4.0)."
    for c in ("B1", "B2"):
        inp[c].fill = INPUT
        inp[c].font = _f(BLUE)
    inp["B1"].number_format = "0%"
    inp["B3"].number_format = "0.000"
    inp["B3"].font = _f(GREEN)
    for r in (1, 2, 3, 5, 6):
        inp[f"A{r}"].font = _f(bold=r <= 3)
    inp.column_dimensions["A"].width = 26
    inp.column_dimensions["B"].width = 12

    zt = wb.create_sheet("Z table")
    zt.append(["Service level", "z"])
    for lvl, z in Z_TABLE:
        zt.append([lvl, z])
    for row in zt.iter_rows():
        for c in row:
            c.font = _f(BLUE if c.row > 1 else BLACK, bold=c.row == 1)
    for r in range(2, 7):
        zt[f"A{r}"].number_format = "0%"

    pl = wb.create_sheet("Plan")
    wk0, wk1 = 3, 3 + H - 1                     # forecast columns C..J
    c_sd, c_ltd, c_ss, c_rop, c_oh, c_ord = (get_column_letter(wk1 + i) for i in range(1, 7))
    head = ["Stock code", "Description"] + week_labels + [
        "Backtest error SD (units/wk)", "Lead-time demand", "Safety stock", "Reorder point", "Stock on hand", "Suggested order"]
    pl.append(head)
    pl.append(["", "week #"] + list(range(1, H + 1)) + [""] * 6)
    for i in range(P):
        r = i + 3
        row = [codes[i], descriptions[i]] + [round(float(v), 0) for v in forecast[i]] + [round(float(error_sd[i]), 1)]
        pl.append(row)
        fc = f"{get_column_letter(wk0)}{r}:{get_column_letter(wk1)}{r}"
        hdr = f"${get_column_letter(wk0)}$2:${get_column_letter(wk1)}$2"
        pl[f"{c_ltd}{r}"] = f'=SUMIF({hdr},"<="&Inputs!$B$2,{fc})'
        pl[f"{c_ss}{r}"] = f"=ROUND(Inputs!$B$3*{c_sd}{r}*SQRT(Inputs!$B$2),0)"
        pl[f"{c_rop}{r}"] = f"={c_ltd}{r}+{c_ss}{r}"
        pl[f"{c_oh}{r}"] = 0
        pl[f"{c_ord}{r}"] = f"=MAX(0,{c_rop}{r}-{c_oh}{r})"
    last = P + 2
    tot = last + 1
    pl[f"B{tot}"] = "Total"
    for col in [get_column_letter(c) for c in range(wk0, wk1 + 1)] + [c_ltd, c_ss, c_rop, c_oh, c_ord]:
        pl[f"{col}{tot}"] = f"=SUM({col}3:{col}{last})"
    # styling
    for c in pl[1]:
        c.font, c.fill, c.alignment = _f(bold=True), HEAD, Alignment(wrap_text=True, vertical="top")
    for c in pl[2]:
        c.font = Font(name=FONT, italic=True, color="666666")
    for row in pl.iter_rows(min_row=3, max_row=tot):
        for c in row:
            col = c.column
            c.font = _f(BLUE if (wk0 <= col <= wk1 + 1) and c.row <= last else BLACK, bold=c.row == tot)
            if col >= wk0:
                c.number_format = "#,##0;(#,##0);-" if col != wk1 + 1 else "#,##0.0"
    for r in range(3, last + 1):
        pl[f"{c_oh}{r}"].fill = INPUT
        pl[f"{c_oh}{r}"].font = _f(BLUE)
    for c in pl[tot]:
        c.border = Border(top=Side(style="thin"))
    pl[f"{c_sd}1"].comment = Comment("Standard deviation of weekly forecast errors on the backtest folds.", "model")
    pl.freeze_panes = "C3"
    pl.column_dimensions["A"].width = 11
    pl.column_dimensions["B"].width = 34
    for col in range(wk0, wk1 + 7):
        pl.column_dimensions[get_column_letter(col)].width = 12
    pl.row_dimensions[1].height = 45
    wb.move_sheet("Plan", offset=-2)
    wb.active = 0
    wb.save(path)

    z = dict(Z_TABLE)[service_level]
    ltd = forecast[:, :lead_time].round(0).sum(axis=1)
    ss = np.round(z * error_sd.round(1) * np.sqrt(lead_time), 0)
    return {"lead_time_demand": ltd, "safety_stock": ss, "reorder_point": ltd + ss, "suggested_order": np.maximum(0, ltd + ss)}
