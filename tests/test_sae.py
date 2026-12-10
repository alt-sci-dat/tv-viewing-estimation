import numpy as np
import pandas as pd
import pytest

from tvest.covariates import age_structure, synthetic_estimate
from tvest.sae import benchmark, fit_fay_herriot, gvf_smooth, reml_loglik


def _simulate(m=60, sigma2=100.0, seed=0, psi=None):
    rng = np.random.default_rng(seed)
    x = np.column_stack([np.ones(m), rng.normal(0, 1, m)])
    beta = np.array([160.0, 20.0])
    psi = rng.uniform(50, 800, m) if psi is None else psi
    theta = x @ beta + rng.normal(0, np.sqrt(sigma2), m)
    y = theta + rng.normal(0, np.sqrt(psi))
    return y, x, psi, theta


def test_tiny_sampling_variance_returns_direct_estimate():
    y, x, _, _ = _simulate()
    fit = fit_fay_herriot(y, x, np.full(len(y), 1e-8))
    np.testing.assert_allclose(fit.eblup, y, atol=1e-4)


def test_huge_sampling_variance_returns_synthetic_estimate():
    y, x, _, _ = _simulate()
    fit = fit_fay_herriot(y, x, np.full(len(y), 1e9))
    np.testing.assert_allclose(fit.eblup, fit.synthetic, rtol=1e-6)


def test_reml_matches_brute_force_grid():
    y, x, psi, _ = _simulate(seed=3)
    fit = fit_fay_herriot(y, x, psi)
    grid = np.linspace(0, 2000, 20001)
    best = grid[np.argmax([reml_loglik(s, y, x, psi) for s in grid])]
    assert fit.sigma2_u == pytest.approx(best, abs=0.2)


def test_reml_recovers_sigma2_in_large_simulation():
    y, x, psi, _ = _simulate(m=3000, sigma2=150.0, seed=1)
    assert fit_fay_herriot(y, x, psi).sigma2_u == pytest.approx(150.0, rel=0.2)


def test_boundary_zero_when_no_area_effect():
    rng = np.random.default_rng(2)
    m = 80
    x = np.column_stack([np.ones(m), rng.normal(size=m)])
    psi = np.full(m, 400.0)
    y = x @ np.array([150.0, 10.0]) + rng.normal(0, 20, m)  # pure sampling noise
    fit = fit_fay_herriot(y, x, psi)
    assert fit.sigma2_u < 30
    if fit.sigma2_u == 0:
        np.testing.assert_allclose(fit.eblup, fit.synthetic)


def test_shrinkage_is_stronger_for_noisier_areas_and_eblup_beats_direct():
    errs_direct, errs_eblup = [], []
    for seed in range(40):
        y, x, psi, theta = _simulate(seed=seed)
        fit = fit_fay_herriot(y, x, psi)
        if fit.sigma2_u > 0:  # gamma = s2 / (s2 + psi) is strictly decreasing in psi
            assert np.all(np.diff(fit.gamma[np.argsort(psi)]) < 0)
        errs_direct.append(np.mean((y - theta) ** 2))
        errs_eblup.append(np.mean((fit.eblup - theta) ** 2))
    assert np.mean(errs_eblup) < 0.6 * np.mean(errs_direct)


def test_prasad_rao_mse_is_calibrated_on_average():
    """Mean estimated MSE should be close to the empirical MSE over repeated samples."""
    rng = np.random.default_rng(10)
    m = 60
    x = np.column_stack([np.ones(m), rng.normal(0, 1, m)])
    psi = rng.uniform(50, 800, m)
    est, emp = [], []
    for _ in range(300):
        theta = x @ np.array([160.0, 20.0]) + rng.normal(0, 10, m)
        y = theta + rng.normal(0, np.sqrt(psi))
        fit = fit_fay_herriot(y, x, psi)
        est.append(fit.mse.mean())
        emp.append(np.mean((fit.eblup - theta) ** 2))
    assert np.mean(est) == pytest.approx(np.mean(emp), rel=0.25)


def test_benchmark_hits_target():
    est, pop = np.array([100.0, 200.0]), np.array([1.0, 3.0])
    out = benchmark(est, pop, target=150.0)
    assert np.sum(out * pop) / pop.sum() == pytest.approx(150.0)


def test_gvf_smooth():
    psi, s2 = gvf_smooth(np.array([10.0, 5.0, 2.0]), np.array([10, 20, 100]))
    assert s2 == pytest.approx(100.0)
    np.testing.assert_allclose(psi, [10.0, 5.0, 1.0])


def test_age_structure_and_synthetic():
    ages = np.arange(0, 86)
    popest = pd.DataFrame({
        "STATE": 6, "SEX": 0, "AGE": ages,
        "POPEST2022_CIV": np.where(ages >= 65, 2.0, 1.0),
    })  # fmt: skip
    cov = age_structure(popest)
    row = cov.iloc[0]
    n15 = (85 - 15 + 1) + (85 - 65 + 1)  # ages 15..85 plus the extra weight at 65+
    assert row.state == "CA"
    assert row.pct_65plus == pytest.approx(100 * 2 * 21 / n15)
    shares = [c for c in cov.columns if c.startswith("share_")]
    assert cov[shares].sum(axis=1).iloc[0] == pytest.approx(1.0)
    rate = pd.Series(100.0, index=["15-24", "25-34", "35-44", "45-54", "55-64", "65-74", "75+"])
    assert synthetic_estimate(cov, rate).iloc[0] == pytest.approx(100.0)


def test_state_estimates_table_columns_and_benchmark():
    from tvest.estimate import estimate_mean
    from tvest.sae import state_estimates

    rng = np.random.default_rng(3)
    states = {"AK": "West", "CA": "West", "TX": "South", "NY": "Northeast", "OH": "Midwest",
              "FL": "South", "WA": "West", "IL": "Midwest"}  # fmt: skip
    sizes = [40, 900, 700, 600, 300, 650, 200, 400]
    df = pd.concat(
        pd.DataFrame({"state": s, "region": r,
                      "tv_min": rng.gamma(2, 80, k), "TUFINLWGT": rng.uniform(1, 3, k)})
        for (s, r), k in zip(states.items(), sizes, strict=True)
    ).reset_index(drop=True)  # fmt: skip
    for i in range(1, 161):
        df[f"FINLWGT{i:03d}"] = df.TUFINLWGT * rng.uniform(0.8, 1.2, len(df))
    cov = pd.DataFrame({"state": list(states), "pct_65plus": rng.uniform(14, 22, 8),
                        "pct_15_24": rng.uniform(11, 15, 8)})  # fmt: skip
    out = state_estimates(df, cov)
    assert len(out) == 8 and out.gamma.between(0, 1).all()
    pop = df.groupby("state").TUFINLWGT.sum().reindex(out.state).to_numpy()
    bench = np.sum(pop * out.eblup_benchmarked) / pop.sum()
    assert bench == pytest.approx(estimate_mean(df)["estimate"])
    assert out.set_index("state").loc["AK", "region"] == "West"
