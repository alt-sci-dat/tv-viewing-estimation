import numpy as np
import pandas as pd
import pytest

from tvest.estimate import (
    N_REPLICATES,
    domain_estimates,
    estimate_mean,
    rep_columns,
    replicate_means,
    sdr_variance,
    weighted_mean,
    weighted_share,
)


def _frame(y, w, rep_w):
    df = pd.DataFrame({"tv_min": y, "TUFINLWGT": w})
    reps = pd.DataFrame(rep_w, columns=[f"FINLWGT{r:03d}" for r in range(1, N_REPLICATES + 1)])
    return pd.concat([df, reps], axis=1)


def test_weighted_mean_by_hand():
    assert weighted_mean([100, 200], [1, 3]) == pytest.approx(175)


def test_replicates_equal_to_main_weight_give_zero_se():
    w = np.array([1.0, 2.0, 3.0])
    df = _frame([10, 20, 30], w, np.tile(w[:, None], N_REPLICATES))
    assert estimate_mean(df)["se"] == pytest.approx(0)


def test_sdr_variance_by_hand():
    # Two replicates deviate by ±1, the rest by 0: Var = 4/160 * (1 + 1)
    theta_r = np.zeros(N_REPLICATES)
    theta_r[:2] = [1.0, -1.0]
    assert sdr_variance(0.0, theta_r) == pytest.approx(4 / 160 * 2)


def test_replicate_means_vectorised_matches_loop():
    rng = np.random.default_rng(0)
    y, rep_w = rng.integers(0, 600, 50), rng.uniform(0.5, 2, (50, N_REPLICATES))
    loop = [weighted_mean(y, rep_w[:, r]) for r in range(N_REPLICATES)]
    np.testing.assert_allclose(replicate_means(y, rep_w), loop)


def test_domain_estimates_partition_and_ci():
    rng = np.random.default_rng(1)
    n = 200
    w = rng.uniform(1, 5, n)
    df = _frame(rng.integers(0, 500, n), w, w[:, None] * rng.uniform(0.9, 1.1, (n, N_REPLICATES)))
    df["grp"] = np.where(np.arange(n) < 80, "a", "b")
    out = domain_estimates(df, "grp").set_index("grp")
    assert out.loc["a", "n"] == 80 and out.loc["b", "n"] == 120
    assert (out.ci_low < out.estimate).all() and (out.estimate < out.ci_high).all()
    sub = df[df.grp == "a"]
    assert out.loc["a", "estimate"] == pytest.approx(weighted_mean(sub.tv_min, sub.TUFINLWGT))


def test_weighted_share_sums_to_one():
    df = pd.DataFrame({"g": ["x", "y", "y"], "TUFINLWGT": [1.0, 1.0, 2.0]})
    s = weighted_share(df, "g")
    assert s["x"] == pytest.approx(0.25) and s.sum() == pytest.approx(1)


def test_rep_columns_requires_160():
    with pytest.raises(ValueError):
        rep_columns(pd.DataFrame({"FINLWGT001": [1.0]}))
