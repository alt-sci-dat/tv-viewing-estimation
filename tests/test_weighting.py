import numpy as np
import pandas as pd
import pytest

from tvest.weighting import (
    draw_panel,
    effective_sample_size,
    kish_deff,
    population_margins,
    poststratify,
    rake,
    summarise_experiment,
    trim_and_rake,
)


@pytest.fixture
def toy():
    # 2x2 sample: sex x age with uneven counts
    return pd.DataFrame(
        {"sex": ["M", "M", "M", "F", "F", "F", "F", "F"],
         "age": ["old", "old", "young", "old", "old", "old", "young", "young"]}
    )  # fmt: skip


def _margins():
    return {
        "sex": pd.Series({"M": 50.0, "F": 50.0}),
        "age": pd.Series({"old": 40.0, "young": 60.0}),
    }


def test_rake_hits_every_margin(toy):
    res = rake(toy, _margins(), tol=1e-10)
    assert res.converged
    w = pd.Series(res.weights, index=toy.index)
    for var, target in _margins().items():
        got = w.groupby(toy[var]).sum().reindex(target.index)
        np.testing.assert_allclose(got, target, rtol=1e-9)


def test_rake_matches_closed_form_two_by_two(toy):
    """IPF on a 2x2 table converges to the unique solution keeping the sample's odds ratio."""
    res = rake(toy, _margins(), tol=1e-12)
    cells = pd.Series(res.weights).groupby([toy.sex, toy.age]).sum()
    # sample cell counts: M-old 2, M-young 1, F-old 3, F-young 2 -> odds ratio (2*2)/(1*3)
    or_sample = (2 * 2) / (1 * 3)
    or_raked = (cells["M", "old"] * cells["F", "young"]) / (cells["M", "young"] * cells["F", "old"])
    assert or_raked == pytest.approx(or_sample, rel=1e-8)


def test_rake_already_balanced_keeps_equal_weights():
    df = pd.DataFrame({"g": ["a", "b", "a", "b"]})
    res = rake(df, {"g": pd.Series({"a": 2.0, "b": 2.0})})
    np.testing.assert_allclose(res.weights, 1.0)
    assert res.iterations == 1


def test_rake_rejects_empty_category(toy):
    margins = {"sex": pd.Series({"M": 1.0, "F": 1.0, "X": 1.0})}
    with pytest.raises(ValueError, match="no sample units"):
        rake(toy, margins)


def test_trim_caps_weights_and_keeps_margins_close(toy):
    res = trim_and_rake(toy, _margins(), cap_ratio=1.6)
    assert res.weights.max() <= 1.6 * res.weights.mean() * 1.05
    w = pd.Series(res.weights, index=toy.index)
    got = w.groupby(toy.age).sum()
    assert got["young"] / got.sum() == pytest.approx(0.6, abs=0.05)


def test_kish_deff_and_ess():
    assert kish_deff(np.ones(10)) == pytest.approx(1)
    w = np.array([1.0, 3.0])  # CV^2 = 0.25 -> deff 1.25
    assert kish_deff(w) == pytest.approx(1.25)
    assert effective_sample_size(w) == pytest.approx(2 / 1.25)


def test_poststratify_reproduces_cell_totals(toy):
    cells = pd.Series({("F", "old"): 30.0, ("F", "young"): 20.0, ("M", "old"): 10.0,
                       ("M", "young"): 40.0})  # fmt: skip
    cells.index = pd.MultiIndex.from_tuples(cells.index)
    w = poststratify(toy, cells, ["sex", "age"])
    got = pd.Series(w).groupby([toy.sex, toy.age]).sum()
    np.testing.assert_allclose(got.reindex(cells.index), cells)


def test_population_margins_scale():
    pop = pd.DataFrame({"g": ["a", "b", "b"], "TUFINLWGT": [1.0, 2.0, 3.0]})
    m = population_margins(pop, ["g"], scale=2)
    assert m["g"].to_dict() == {"a": 2.0, "b": 10.0}


def test_unskewed_panel_is_unbiased_on_average():
    """Drawing pi ~ w with no skew makes the panel self-representing."""
    rng = np.random.default_rng(0)
    n = 4000
    pop = pd.DataFrame({
        "TUFINLWGT": rng.uniform(1, 10, n),
        "TEAGE": rng.integers(15, 85, n),
        "HEFAMINC": rng.integers(1, 17, n),
    })  # fmt: skip
    pop["y"] = pop.TEAGE * 2.0
    truth = np.average(pop.y, weights=pop.TUFINLWGT)
    draws = [draw_panel(pop, 500, rng).y.mean() for _ in range(300)]
    assert np.mean(draws) == pytest.approx(truth, rel=0.01)
    skewed = [draw_panel(pop, 500, rng, beta_age=1.0).y.mean() for _ in range(50)]
    assert np.mean(skewed) > truth * 1.1


def test_summarise_experiment_bias_removed():
    res = pd.DataFrame({
        "scenario": ["s"] * 4, "rep": [0, 1, 0, 1],
        "estimator": ["Unweighted", "Unweighted", "Raked", "Raked"],
        "n": [100] * 4, "estimate": [110, 110, 101, 101], "error": [10, 10, 1, 1],
        "deff": [1, 1, 2, 2],
    })  # fmt: skip
    out = summarise_experiment(res).set_index("estimator")
    assert out.loc["Raked", "bias_removed_pct"] == pytest.approx(90)
    assert out.loc["Raked", "ess"] == pytest.approx(50)
