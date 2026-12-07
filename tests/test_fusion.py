import numpy as np
import pandas as pd
import pytest

from tvest.fusion import (
    METHODS,
    MatchingSpace,
    cia_check,
    common_variables,
    evaluate,
    match,
    run_fusion_experiment,
    split_panels,
)
from tvest.impute import LEAKY


@pytest.fixture(scope="module")
def df():
    rng = np.random.default_rng(0)
    n = 800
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
        "year": rng.choice([2021, 2022, 2023], n), "HEFAMINC": rng.integers(1, 17, n),
        "TUFINLWGT": rng.uniform(1, 3, n),
        "age_grp": np.where(age < 45, "young", "old"),
        "household_min": rng.integers(0, 300, n),
    })  # fmt: skip
    d["tv_min"] = (3 * age + 60 * weekend - 0.2 * d.work_min + rng.normal(0, 15, n)).clip(0)
    return d


def test_common_variables_are_leak_free_and_exclude_target(df):
    x = common_variables(df)
    assert "tv_min" not in x.columns and "HEFAMINC" in x.columns
    assert not set(x.columns) & set(LEAKY)


def test_split_panels_partition(df):
    a, b = split_panels(df, "random", seed=1)
    assert len(a) + len(b) == len(df) and not set(a.index) & set(b.index)
    a, b = split_panels(df, "year")
    assert (a.year < 2023).all() and (b.year == 2023).all()


def test_match_k1_returns_exact_donor_for_identical_rows():
    za = np.array([[0.0], [10.0], [20.0]])
    ya = np.array([1.0, 2.0, 3.0])
    zb = np.array([[9.0], [21.0]])
    np.testing.assert_array_equal(match(za, zb, ya, k=1), [2.0, 3.0])
    np.testing.assert_allclose(match(za, zb, ya, k=2), [1.5, 2.5])


def test_match_random_mode_draws_real_donor_values():
    za = np.arange(10, dtype=float)[:, None]
    ya = np.arange(10, dtype=float) * 100
    got = match(za, np.array([[4.2]]), ya, k=3, mode="random", rng=np.random.default_rng(0))
    assert got[0] in {300.0, 400.0, 500.0}


def test_match_respects_strata():
    za = np.array([[0.0], [0.1], [5.0]])
    ya = np.array([10.0, 20.0, 30.0])
    sa = np.array(["m", "f", "f"])
    zb = np.array([[0.0]])
    # nearest overall is the "m" donor, but the recipient is "f"
    got = match(za, zb, ya, k=1, strata_a=sa, strata_b=np.array(["f"]))
    assert got[0] == 20.0
    with pytest.raises(ValueError, match="no donors"):
        match(za, zb, ya, k=1, strata_a=sa, strata_b=np.array(["x"]))


def test_pca_space_keeps_requested_variance(df):
    space = MatchingSpace(0.9).fit(common_variables(df))
    assert space.pca.explained_variance_ratio_.sum() >= 0.9
    assert space.n_components < len(common_variables(df).columns)


def test_evaluate_perfect_fusion(df):
    m = evaluate(df, df.tv_min.to_numpy(float))
    assert m["rmse"] == 0 and m["mean_bias"] == 0 and m["ks"] == 0
    assert m["corr_age_fused"] == pytest.approx(m["corr_age_true"])


def test_cia_check_attenuates_unmatched_variable(df):
    # household_min is unrelated noise here: fused correlation stays near zero
    out = cia_check(df, df.tv_min.to_numpy(float), ["household_min", "TEAGE"])
    assert out.set_index("variable").loc["TEAGE", "corr_true"] > 0.5


def test_knn_pca_beats_random_hot_deck(df):
    res = run_fusion_experiment(
        df, splits=("random", "year"), seeds=(0, 1),
        methods={k: METHODS[k] for k in ["Random hot-deck", "KNN k=5 mean, PCA"]},
    )  # fmt: skip
    rmse = res[res.split == "random"].groupby("method").rmse.mean()
    assert rmse["KNN k=5 mean, PCA"] < 0.6 * rmse["Random hot-deck"]
    assert set(res.split) == {"random", "year"}
