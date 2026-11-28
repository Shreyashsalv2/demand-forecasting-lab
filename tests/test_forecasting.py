import shutil

import numpy as np
import pandas as pd
import pytest

from dflab import backtest, excel, features, metrics, models, prep


@pytest.fixture(scope="module")
def panel(raw_parquet):
    w = prep.weekly_from_parquet(raw_parquet)
    return features.make_panel(w, features.select_products(w, w.week.max(), n=6))


def test_panel_is_dense(panel):
    assert panel.units.shape == (6, panel.T) and (panel.units >= 0).all()
    assert (pd.Series(panel.weeks).diff().dropna() == pd.Timedelta(weeks=1)).all()


def test_features_never_see_the_future(panel):
    o = 80
    before = features.rows_at_origin(panel, o)
    changed = features.Panel(panel.weeks, panel.products, panel.units.copy())
    changed.units[:, o:] = 999.0                        # rewrite everything from the origin on
    after = features.rows_at_origin(changed, o)
    assert before[features.FEATURES].equals(after[features.FEATURES])


def test_training_rows_end_before_origin(panel):
    tr = features.training_rows(panel, 80)
    assert tr["target_index"].max() < 80 and tr["origin"].min() >= features.SEASON


def test_product_selection_ignores_later_data(raw_parquet):
    w = prep.weekly_from_parquet(raw_parquet)
    cutoff = w.week.min() + pd.Timedelta(weeks=60)
    later = w.copy()
    later.loc[later.week >= cutoff, "units"] *= 100
    assert features.select_products(w, cutoff, 5) == features.select_products(later, cutoff, 5)


def test_baselines(panel):
    sn = models.seasonal_naive(panel, 80)
    assert np.array_equal(sn[:, 0], panel.units[:, 80 - 52]) and np.array_equal(sn[:, 7], panel.units[:, 87 - 52])
    ma = models.moving_average(panel, 80)
    assert np.allclose(ma[:, 3], panel.units[:, 76:80].mean(1))


def test_learned_models_shape_and_determinism(panel):
    for m in (models.GradientBoosting(), models.NeuralNet(epochs=5)):
        a, b = m.forecast(panel, 80), m.forecast(panel, 80)
        assert a.shape == (6, 8) and (a >= 0).all() and np.isfinite(a).all()
        assert np.array_equal(a, b)


@pytest.mark.skipif(shutil.which("Rscript") is None, reason="R not installed")
def test_r_exponential_smoothing(panel):
    f = models.ExpSmoothingR().forecast_many(panel, [70, 80])
    assert f[80].shape == (6, 8) and (f[80] >= 0).all()


def test_metrics_and_origins():
    y, f = np.array([[10.0, 0.0], [5.0, 5.0]]), np.array([[8.0, 1.0], [5.0, 6.0]])
    assert metrics.wape(y, f) == pytest.approx(4 / 20) and metrics.bias(y, f) == pytest.approx(0 / 20)
    folds, test_o = backtest.origins(105)
    assert test_o == 97 and folds[-1] == 89 and folds == sorted(folds) and len(folds) == 8


def test_excel_formulas_match_python(tmp_path):
    from pycel import ExcelCompiler
    f = np.array([[10.0, 12.0, 9.0, 11.0, 10.0, 10.0, 10.0, 10.0], [100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0]])
    sd = np.array([2.0, 15.0])
    path = tmp_path / "plan.xlsx"
    plan = excel.build(path, ["21000", "21001"], ["A", "B"], [f"w{i}" for i in range(1, 9)], f, sd, "test", 0.95, 2)
    xl = ExcelCompiler(filename=str(path))
    for i, r in enumerate((3, 4)):
        assert xl.evaluate(f"Plan!L{r}") == pytest.approx(plan["lead_time_demand"][i])
        assert xl.evaluate(f"Plan!M{r}") == pytest.approx(plan["safety_stock"][i])
        assert xl.evaluate(f"Plan!P{r}") == pytest.approx(plan["suggested_order"][i])
    assert plan["lead_time_demand"].tolist() == [22.0, 190.0]
