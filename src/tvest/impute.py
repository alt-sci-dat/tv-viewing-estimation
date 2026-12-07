"""Missing-value imputation study: hide known values, impute, score against the truth.

ATUS demographics arrive already imputed by BLS/CPS, so we create missingness on purpose.
Two columns are masked independently at the same rate: ``tv_min``, the target we care
about, and ``HEFAMINC``, the income bracket. With more than one column missing, chained
(MICE-style) imputation has something to iterate over.

Leakage guard: a diary sums to 1,440 minutes, so TV can be rebuilt almost exactly
from the full set of activity groups. Imputers therefore see only demographics,
calendar, and two activity totals (work and sleep). See ``FEATURES``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer
from sklearn.linear_model import BayesianRidge

WEIGHT = "TUFINLWGT"
TARGETS = ("tv_min", "HEFAMINC")
NUMERIC = ("TEAGE", "PEEDUCA", "TRCHILDNUM", "TRNUMHOU", "work_min", "sleep_min")
BINARY = ("weekend", "employed", "female", "metro_flag")
CATEGORICAL = ("race_eth", "region", "labor_force", "year")
FEATURES = NUMERIC + BINARY + CATEGORICAL
# Activity groups that, together with TV, close the 1,440-minute identity.
LEAKY = (
    "personal_care_min", "household_min", "caring_min", "education_min",
    "shopping_services_min", "eating_min", "leisure_non_tv_min", "sports_min",
    "religious_volunteer_min", "phone_min", "travel_min", "total_min",
)  # fmt: skip


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric feature matrix (one-hot categoricals) followed by the target columns."""
    base = pd.DataFrame(index=df.index)
    for c in NUMERIC:
        base[c] = df[c].astype(float)
    base["weekend"] = df["weekend"].astype(float)
    base["employed"] = df["employed"].astype(float)
    base["female"] = (df["sex"] == "Female").astype(float)
    base["metro_flag"] = (df["metro"] == "Metro").astype(float)
    dummies = pd.get_dummies(df[list(CATEGORICAL)].astype(str), drop_first=True, dtype=float)
    out = pd.concat([base, dummies], axis=1)
    for t in TARGETS:
        out[t] = df[t].astype(float)
    leaked = [c for c in out.columns if c in LEAKY]
    if leaked:
        raise AssertionError(f"leaky columns in design matrix: {leaked}")
    return out


# ---------------------------------------------------------------------------
# Masking mechanisms
# ---------------------------------------------------------------------------


def _calibrate(logit: np.ndarray, rate: float) -> np.ndarray:
    """Shift a logit so mean(sigmoid(logit + c)) == rate (bisection on c)."""
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if np.mean(1 / (1 + np.exp(-(logit + mid)))) > rate:
            hi = mid
        else:
            lo = mid
    return 1 / (1 + np.exp(-(logit + (lo + hi) / 2)))


def make_mask(
    df: pd.DataFrame, rate: float, mechanism: str, rng: np.random.Generator
) -> np.ndarray:
    """Boolean mask (True = hide). MCAR is uniform; MAR depends only on observed covariates.

    MAR: younger, employed respondents with weekday diaries are more likely to have
    the value missing (e.g. a busy-panelist non-response pattern).
    """
    n = len(df)
    if mechanism == "MCAR":
        return rng.random(n) < rate
    if mechanism == "MAR":
        z_age = ((df["TEAGE"] - df["TEAGE"].mean()) / df["TEAGE"].std()).to_numpy()
        logit = (
            -1.0 * z_age
            + 0.6 * df["employed"].to_numpy(float)
            - 0.5 * df["weekend"].to_numpy(float)
        )
        return rng.random(n) < _calibrate(logit, rate)
    raise ValueError(f"unknown mechanism {mechanism!r}")


# ---------------------------------------------------------------------------
# Imputation methods. Each takes the masked design matrix (NaN = missing) and returns
# a completed copy. None of them ever sees the hidden truth.
# ---------------------------------------------------------------------------

Imputer = Callable[[pd.DataFrame, np.random.Generator], pd.DataFrame]


def impute_mean(x: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    return x.fillna(x[list(TARGETS)].mean())


def impute_group_mean(
    x: pd.DataFrame, rng: np.random.Generator, cells: pd.Series | None = None
) -> pd.DataFrame:
    """Cell mean by age band × sex × weekend (falls back to the overall mean)."""
    if cells is None:
        cells = (
            pd.cut(x["TEAGE"], [14, 24, 34, 44, 54, 64, 74, 90]).astype(str)
            + "|" + x["female"].astype(str) + "|" + x["weekend"].astype(str)
        )  # fmt: skip
    out = x.copy()
    for t in TARGETS:
        fill = x[t].groupby(cells).transform("mean").fillna(x[t].mean())
        out[t] = x[t].fillna(fill)
    return out


def impute_knn(x: pd.DataFrame, rng: np.random.Generator, k: int = 10) -> pd.DataFrame:
    """KNN on standardised columns; distances use every non-missing coordinate."""
    mu, sd = x.mean(), x.std().replace(0, 1)
    z = (x - mu) / sd
    filled = KNNImputer(n_neighbors=k, weights="uniform").fit_transform(z)
    return pd.DataFrame(filled, index=x.index, columns=x.columns) * sd + mu


def impute_mice(
    x: pd.DataFrame, rng: np.random.Generator, sample_posterior: bool = False
) -> pd.DataFrame:
    """Chained equations with Bayesian ridge; ``sample_posterior`` draws instead of means."""
    imp = IterativeImputer(
        estimator=BayesianRidge(),
        max_iter=10,
        sample_posterior=sample_posterior,
        random_state=int(rng.integers(1 << 31)),
        skip_complete=True,
    )
    return pd.DataFrame(imp.fit_transform(x), index=x.index, columns=x.columns)


def pmm_draw(
    pred_obs: np.ndarray,
    y_obs: np.ndarray,
    pred_miss: np.ndarray,
    rng: np.random.Generator,
    k: int = 5,
) -> np.ndarray:
    """Predictive mean matching: for each missing row, pick one of the ``k`` observed rows
    whose predicted value is closest, and use that row's *observed* value.

    Imputed values are always real observed values, so zeros stay zeros and nothing
    goes negative.
    """
    order = np.argsort(pred_obs)
    sorted_pred, sorted_y = pred_obs[order], y_obs[order]
    pos = np.searchsorted(sorted_pred, pred_miss)
    lo = np.clip(pos - k, 0, len(sorted_pred) - 2 * k)
    window = lo[:, None] + np.arange(2 * k)[None, :]  # 2k candidates around each position
    dist = np.abs(sorted_pred[window] - pred_miss[:, None])
    nearest = np.take_along_axis(window, np.argsort(dist, axis=1)[:, :k], axis=1)
    pick = nearest[np.arange(len(pred_miss)), rng.integers(0, k, len(pred_miss))]
    return sorted_y[pick]


def impute_gbm(x: pd.DataFrame, rng: np.random.Generator, draw: str | None = None) -> pd.DataFrame:
    """Model-based: gradient boosting per target, trained on rows where it is observed.

    The other target may be missing in the features; HistGB handles NaN natively.
    ``draw`` adds randomness so the imputed values keep the spread of the distribution:
    ``"noise"`` adds a resampled training residual (symmetric, so it can go below zero
    and needs clipping); ``"pmm"`` uses predictive mean matching.
    """
    out = x.copy()
    for t in TARGETS:
        miss = x[t].isna()
        if not miss.any():
            continue
        feats = x.drop(columns=[t])
        model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
            random_state=int(rng.integers(1 << 31)),
        )  # fmt: skip
        model.fit(feats[~miss], x.loc[~miss, t])
        pred = model.predict(feats[miss])
        if draw == "noise":
            resid = x.loc[~miss, t].to_numpy() - model.predict(feats[~miss])
            pred = pred + rng.choice(resid, size=miss.sum(), replace=True)
        elif draw == "pmm":
            pred = pmm_draw(model.predict(feats[~miss]), x.loc[~miss, t].to_numpy(), pred, rng)
        elif draw is not None:
            raise ValueError(f"unknown draw {draw!r}")
        out.loc[miss, t] = pred
    return out


METHODS: dict[str, Imputer] = {
    "Mean": impute_mean,
    "Group mean (age×sex×weekend)": impute_group_mean,
    "KNN (k=10)": impute_knn,
    "MICE (Bayesian ridge)": impute_mice,
    "MICE (posterior draws)": lambda x, rng: impute_mice(x, rng, sample_posterior=True),
    "Gradient boosting": impute_gbm,
    "Gradient boosting + residual noise": lambda x, rng: impute_gbm(x, rng, draw="noise"),
    "Gradient boosting + PMM": lambda x, rng: impute_gbm(x, rng, draw="pmm"),
}


def clip_to_domain(x: pd.DataFrame) -> pd.DataFrame:
    """TV minutes live in [0, 1440]; income brackets in [1, 16]."""
    out = x.copy()
    out["tv_min"] = out["tv_min"].clip(0, 1440)
    out["HEFAMINC"] = out["HEFAMINC"].clip(1, 16)
    return out


# ---------------------------------------------------------------------------
# Metrics and experiment
# ---------------------------------------------------------------------------


def score(
    truth: pd.Series, imputed: pd.Series, mask: np.ndarray, weights: np.ndarray
) -> dict[str, float]:
    """Scores computed on masked cells, plus the bias of the completed-data weighted mean."""
    t, p = truth.to_numpy(float)[mask], imputed.to_numpy(float)[mask]
    true_mean = np.average(truth, weights=weights)
    return {
        "rmse": float(np.sqrt(np.mean((p - t) ** 2))),
        "mae": float(np.mean(np.abs(p - t))),
        "wasserstein": float(wasserstein_distance(t, p)),
        "sd_ratio": float(np.std(p) / np.std(t)),
        "mean_bias": float(np.average(imputed, weights=weights) - true_mean),
    }


def run_imputation_experiment(
    df: pd.DataFrame,
    rates: Sequence[float] = (0.1, 0.2, 0.3),
    mechanisms: Sequence[str] = ("MCAR", "MAR"),
    seeds: Sequence[int] = range(10),
    methods: Mapping[str, Imputer] | None = None,
) -> pd.DataFrame:
    """One row per (mechanism, rate, seed, method, target) with the metrics from ``score``."""
    methods = METHODS if methods is None else methods
    full = design_matrix(df)
    w = df[WEIGHT].to_numpy(float)
    rows = []
    for mech in mechanisms:
        for rate in rates:
            for seed in seeds:
                rng = np.random.default_rng([seed, int(rate * 100), mech == "MAR"])
                masks = {t: make_mask(df, rate, mech, rng) for t in TARGETS}
                x = full.copy()
                for t, m in masks.items():
                    x.loc[m, t] = np.nan
                for name, fn in methods.items():
                    done = clip_to_domain(fn(x, np.random.default_rng(seed)))
                    for t in TARGETS:
                        rows.append(
                            {"mechanism": mech, "rate": rate, "seed": seed, "method": name,
                             "target": t, **score(full[t], done[t], masks[t], w)}
                        )  # fmt: skip
    return pd.DataFrame(rows)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    """Mean ± SD over seeds per (target, mechanism, rate, method)."""
    metrics = ["rmse", "mae", "wasserstein", "sd_ratio", "mean_bias"]
    g = results.groupby(["target", "mechanism", "rate", "method"], sort=False)[metrics]
    out = g.mean().join(g.std(), rsuffix="_sd").reset_index()
    return out
