"""Small-area estimation of state TV time: direct estimates vs Fay–Herriot EBLUP.

Area-level Fay–Herriot model for m areas (states):

    θ̂_i = θ_i + e_i,           e_i ~ N(0, ψ_i)    sampling error, ψ_i treated as known
    θ_i  = x_iᵀβ + u_i,         u_i ~ N(0, σ²_u)  area effect beyond the covariates

EBLUP: θ̃_i = γ_i θ̂_i + (1 − γ_i) x_iᵀβ̂, with γ_i = σ²_u / (σ²_u + ψ_i).
Noisy states (large ψ_i) shrink toward the regression prediction; well-measured
states keep their direct estimate. σ²_u is estimated by REML. MSE uses the
Prasad–Rao approximation g1 + g2 + 2·g3.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

# ---------------------------------------------------------------------------
# Sampling variances
# ---------------------------------------------------------------------------


def gvf_smooth(var: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, float]:
    """Generalised variance function ψ_i = s² / n_i.

    Direct replicate variances are themselves noisy in small states. FH treats ψ_i
    as known, so smoothing them is standard practice. s² is the median of var_i·n_i,
    which is robust to a few unstable states.
    """
    var, n = np.asarray(var, float), np.asarray(n, float)
    s2 = float(np.median(var * n))
    return s2 / n, s2


# ---------------------------------------------------------------------------
# Fay–Herriot
# ---------------------------------------------------------------------------


@dataclass
class FHResult:
    beta: np.ndarray
    sigma2_u: float
    gamma: np.ndarray
    synthetic: np.ndarray
    eblup: np.ndarray
    mse: np.ndarray
    g1: np.ndarray
    g2: np.ndarray
    g3: np.ndarray
    loglik: float


def _gls(y: np.ndarray, x: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    xtvx = x.T @ (x / v[:, None])
    xtvx_inv = np.linalg.inv(xtvx)
    beta = xtvx_inv @ (x.T @ (y / v))
    return beta, xtvx_inv


def reml_loglik(sigma2: float, y: np.ndarray, x: np.ndarray, psi: np.ndarray) -> float:
    """Restricted log-likelihood (up to a constant) for a given σ²_u."""
    v = sigma2 + psi
    beta, xtvx_inv = _gls(y, x, v)
    r = y - x @ beta
    _, logdet_xtvx = np.linalg.slogdet(np.linalg.inv(xtvx_inv))
    return float(-0.5 * (np.sum(np.log(v)) + logdet_xtvx + np.sum(r**2 / v)))


def fit_fay_herriot(y: np.ndarray, x: np.ndarray, psi: np.ndarray) -> FHResult:
    """REML fit with EBLUP and Prasad–Rao MSE. ``x`` must include an intercept column."""
    y, x, psi = np.asarray(y, float), np.asarray(x, float), np.asarray(psi, float)
    upper = max(10 * np.var(y), 1e-6)
    opt = minimize_scalar(
        lambda s: -reml_loglik(s, y, x, psi), bounds=(0.0, upper), method="bounded",
        options={"xatol": 1e-8 * upper},
    )  # fmt: skip
    sigma2 = float(opt.x)
    # The bounded optimiser never lands exactly on 0; check the boundary explicitly.
    if reml_loglik(0.0, y, x, psi) >= -opt.fun:
        sigma2 = 0.0

    v = sigma2 + psi
    beta, xtvx_inv = _gls(y, x, v)
    synthetic = x @ beta
    gamma = sigma2 / v
    eblup = gamma * y + (1 - gamma) * synthetic

    g1 = gamma * psi
    g2 = (1 - gamma) ** 2 * np.einsum("ij,jk,ik->i", x, xtvx_inv, x)
    var_sigma2 = 2.0 / np.sum(1.0 / v**2)  # asymptotic REML variance of σ̂²_u
    g3 = psi**2 / v**3 * var_sigma2
    mse = g1 + g2 + 2 * g3
    return FHResult(beta, sigma2, gamma, synthetic, eblup, mse, g1, g2, g3,
                    reml_loglik(sigma2, y, x, psi))  # fmt: skip


def benchmark(est: np.ndarray, pop: np.ndarray, target: float) -> np.ndarray:
    """Ratio benchmarking: rescale so the population-weighted mean equals ``target``."""
    est, pop = np.asarray(est, float), np.asarray(pop, float)
    return est * target / (np.sum(pop * est) / np.sum(pop))


def design(cov: pd.DataFrame, columns: list[str]) -> np.ndarray:
    return np.column_stack([np.ones(len(cov)), cov[columns].to_numpy(float)])


# ---------------------------------------------------------------------------
# Pseudo-truth evaluation
# ---------------------------------------------------------------------------


def pseudo_truth_experiment(
    df: pd.DataFrame,
    areas: pd.DataFrame,
    covariates: list[str],
    n_small: int = 60,
    min_n: int = 500,
    reps: int = 200,
    seed: int = 0,
    y: str = "tv_min",
    weight: str = "TUFINLWGT",
) -> pd.DataFrame:
    """Treat large states' full-sample direct estimates as truth, shrink their samples.

    In each repetition, every state with n ≥ ``min_n`` is subsampled to ``n_small``
    respondents, as if it were Alaska or Wyoming. Its direct estimate and GVF
    variance are recomputed, the FH model is refitted on all 51 states, and the
    direct and EBLUP estimates for the shrunken states are compared with their
    full-sample values.

    ``areas`` holds one row per state with columns state, n, direct, psi and the
    covariates. The truth carries its own sampling error (SE ≈ 4–9 min), small next
    to the error at n = 60 (≈ 20–30 min).
    """
    rng = np.random.default_rng(seed)
    areas = areas.set_index("state")
    big = areas.index[areas.n >= min_n]
    groups = {s: g for s, g in df[df.state.isin(big)].groupby("state")}
    _, s2 = gvf_smooth(areas.var_direct.to_numpy(), areas.n.to_numpy())
    x = design(areas.reset_index(), covariates)
    rows = []
    for r in range(reps):
        yv, psi = areas.direct.to_numpy(float).copy(), areas.psi.to_numpy(float).copy()
        for s in big:
            g = groups[s].sample(n=n_small, random_state=int(rng.integers(1 << 31)))
            i = areas.index.get_loc(s)
            yv[i] = np.average(g[y], weights=g[weight])
            psi[i] = s2 / n_small
        fit = fit_fay_herriot(yv, x, psi)
        for s in big:
            i = areas.index.get_loc(s)
            truth = areas.direct.iloc[i]
            rows.append({"rep": r, "state": s, "truth": truth,
                         "direct_err": yv[i] - truth, "eblup_err": fit.eblup[i] - truth,
                         "gamma": fit.gamma[i], "sigma2_u": fit.sigma2_u})  # fmt: skip
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Production table (used by notebook 06's final model and the automated refresh)
# ---------------------------------------------------------------------------

AGE_COVARIATES = ["pct_65plus", "pct_15_24"]
REGION_COVARIATES = ["reg_South", "reg_West", "reg_Midwest"]  # Northeast is the reference


def state_estimates(df: pd.DataFrame, covariates: pd.DataFrame) -> pd.DataFrame:
    """Direct and benchmarked Fay–Herriot estimates per state, one row per state.

    Same model as notebook 06 (age structure + region), returning the columns of
    ``reports/sae/state_estimates.csv``.
    """
    # Imported here: tvest.estimate does not depend on this module, so no cycle.
    from tvest.estimate import domain_estimates, estimate_mean

    d = domain_estimates(df, "state").rename(columns={"estimate": "direct", "se": "se_direct"})
    d["var_direct"] = d.se_direct**2
    d["psi"], _ = gvf_smooth(d.var_direct, d.n)
    region = df.groupby("state").region.first()
    areas = d.merge(covariates, on="state", validate="one_to_one")
    for r in ["South", "West", "Midwest"]:
        areas[f"reg_{r}"] = (areas.state.map(region) == r).astype(float)
    cols = AGE_COVARIATES + REGION_COVARIATES
    fit = fit_fay_herriot(areas.direct, design(areas, cols), areas.psi)

    res = areas[["state", "n", "direct", "se_direct"]].copy()
    res["eblup"] = fit.eblup
    res["rmse_eblup"] = np.sqrt(fit.mse)
    res["synthetic"] = fit.synthetic
    res["gamma"] = fit.gamma
    res["cv_direct"] = res.se_direct / res.direct
    res["cv_eblup"] = res.rmse_eblup / res.eblup
    pop = df.groupby("state").TUFINLWGT.sum().reindex(res.state).to_numpy()
    res["eblup_benchmarked"] = benchmark(fit.eblup, pop, estimate_mean(df)["estimate"])
    return res.assign(
        direct_hours=res.direct / 60,
        eblup_hours=res.eblup_benchmarked / 60,
        direct_reliable=(res.n >= 100) & (res.cv_direct <= 0.10),
        region=res.state.map(region),
    )
