import numpy as np
import pandas as pd
import pytest

from tvest.impute import (
    LEAKY,
    METHODS,
    TARGETS,
    clip_to_domain,
    design_matrix,
    make_mask,
    run_imputation_experiment,
    score,
    summarise,
)


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 600
    age = rng.integers(15, 86, n)
    employed = rng.random(n) < 0.6
    weekend = rng.random(n) < 0.3
    d = pd.DataFrame({
        "TEAGE": age, "PEEDUCA": rng.integers(31, 47, n), "TRCHILDNUM": rng.integers(0, 3, n),
        "TRNUMHOU": rng.integers(1, 6, n), "work_min": np.where(employed, 480, 0),
        "sleep_min": rng.integers(360, 600, n), "weekend": weekend, "employed": employed,
        "sex": rng.choice(["Male", "Female"], n), "metro": rng.choice(["Metro", "Non-metro"], n),
        "race_eth": rng.choice(["White NH", "Hispanic"], n),
        "region": rng.choice(["South", "West"], n),
        "labor_force": np.where(employed, "Employed", "Not in labor force"),
        "year": rng.choice([2021, 2022], n), "HEFAMINC": rng.integers(1, 17, n),
        "TUFINLWGT": rng.uniform(1, 3, n),
    })  # fmt: skip
    d["tv_min"] = (2 * age + 60 * weekend - 0.1 * d.work_min + rng.normal(0, 20, n)).clip(0)
    d["leisure_non_tv_min"] = 100  # present in df but must never reach the design matrix
    return d


def test_design_matrix_excludes_leaky_activity_groups(df):
    x = design_matrix(df)
    assert not set(x.columns) & set(LEAKY)
    assert list(x.columns[-2:]) == list(TARGETS)
    assert x.notna().all().all()


@pytest.mark.parametrize("mech", ["MCAR", "MAR"])
@pytest.mark.parametrize("rate", [0.1, 0.3])
def test_mask_rate_is_calibrated(df, mech, rate):
    rates = [make_mask(df, rate, mech, np.random.default_rng(s)).mean() for s in range(30)]
    assert np.mean(rates) == pytest.approx(rate, abs=0.015)


def test_mar_mask_depends_on_age(df):
    m = np.mean([make_mask(df, 0.2, "MAR", np.random.default_rng(s)) for s in range(50)], axis=0)
    young, old = df.TEAGE < 30, df.TEAGE > 65
    assert m[young].mean() > 2 * m[old].mean()


@pytest.mark.parametrize("name", list(METHODS))
def test_every_method_fills_only_the_holes(df, name):
    x = design_matrix(df)
    mask = make_mask(df, 0.2, "MCAR", np.random.default_rng(1))
    masked = x.copy()
    masked.loc[mask, "tv_min"] = np.nan
    done = clip_to_domain(METHODS[name](masked, np.random.default_rng(0)))
    assert done.notna().all().all()
    pd.testing.assert_series_equal(done.loc[~mask, "tv_min"], x.loc[~mask, "tv_min"])


def test_score_perfect_and_mean_imputation():
    truth = pd.Series([0.0, 100.0, 200.0, 300.0])
    mask = np.array([True, False, True, False])
    w = np.ones(4)
    perfect = score(truth, truth, mask, w)
    assert perfect["rmse"] == 0 and perfect["mean_bias"] == 0 and perfect["wasserstein"] == 0
    flat = score(truth, pd.Series([150.0, 100.0, 150.0, 300.0]), mask, w)
    assert flat["rmse"] == pytest.approx(np.sqrt((150**2 + 50**2) / 2))
    assert flat["sd_ratio"] == 0


def test_model_beats_mean_on_learnable_signal(df):
    res = run_imputation_experiment(
        df, rates=(0.2,), mechanisms=("MCAR",), seeds=(0, 1),
        methods={k: METHODS[k] for k in ["Mean", "Gradient boosting"]},
    )  # fmt: skip
    s = summarise(res).query("target == 'tv_min'").set_index("method")
    assert s.loc["Gradient boosting", "rmse"] < 0.6 * s.loc["Mean", "rmse"]


def test_pmm_returns_observed_values_from_nearest_predictions():
    from tvest.impute import pmm_draw

    pred_obs = np.arange(100, dtype=float)
    y_obs = np.arange(100, dtype=float) * 10  # y = 10 * pred
    pred_miss = np.array([0.2, 50.4, 99.0])
    draws = np.array([pmm_draw(pred_obs, y_obs, pred_miss, np.random.default_rng(s), k=3)
                      for s in range(50)])  # fmt: skip
    assert np.isin(draws, y_obs).all()
    assert set(draws[:, 0]) <= {0.0, 10.0, 20.0}
    assert set(draws[:, 1]) <= {490.0, 500.0, 510.0}
    assert set(draws[:, 2]) <= {970.0, 980.0, 990.0}
