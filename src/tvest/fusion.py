"""Data fusion (statistical matching): give Panel B respondents TV minutes from Panel A donors.

Panel A ("TV panel") has the common variables X and TV minutes Y.
Panel B ("survey panel") has only X; its true TV minutes are hidden and used only
for scoring.

The common variables are standardised and one-hot encoded, then projected with PCA
fitted on Panel A. Each recipient is matched to its nearest donors in that space.
PCA decorrelates the variables and drops low-variance noise, so the distance is no
longer dominated by groups of correlated or one-hot columns.

Fusion rests on the *conditional independence assumption*: given X, Y in A is as
good as Y in B. Relationships between Y and any variable that is **not** in X can
only survive through X, so they get weaker after fusion. ``cia_check`` measures this.

The common variables are the same leakage-safe set used for imputation, plus income.
A diary sums to 1,440 minutes, so matching on every activity group would hand TV over
by subtraction.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from tvest.impute import design_matrix

WEIGHT = "TUFINLWGT"
Y = "tv_min"
STRATA = ("sex", "age_grp", "weekend")


def common_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Matching variables X: leakage-safe demographics, calendar, work/sleep, income."""
    return design_matrix(df).drop(columns=[Y])


def split_panels(
    df: pd.DataFrame, how: str = "random", seed: int = 0, share_a: float = 0.5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panel A (donors) and Panel B (recipients).

    ``random``: a random split. ``year``: A = 2021–2022, B = 2023, so the donors are
    from earlier years than the recipients (TV time fell over this period).
    """
    if how == "random":
        in_a = np.random.default_rng(seed).random(len(df)) < share_a
    elif how == "year":
        in_a = (df["year"] < 2023).to_numpy()
    else:
        raise ValueError(f"unknown split {how!r}")
    return df.loc[in_a].copy(), df.loc[~in_a].copy()


class MatchingSpace:
    """Standardise → (optional) PCA, fitted on donors only."""

    def __init__(self, variance: float | None = 0.9):
        self.variance = variance
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=variance, svd_solver="full") if variance else None

    def fit(self, xa: pd.DataFrame) -> MatchingSpace:
        self.columns = list(xa.columns)
        z = self.scaler.fit_transform(xa)
        if self.pca is not None:
            self.pca.fit(z)
        return self

    def transform(self, x: pd.DataFrame) -> np.ndarray:
        z = self.scaler.transform(x.reindex(columns=self.columns, fill_value=0.0))
        return self.pca.transform(z) if self.pca is not None else z

    @property
    def n_components(self) -> int:
        return self.pca.n_components_ if self.pca is not None else len(self.columns)


def knn_donors(za: np.ndarray, zb: np.ndarray, k: int) -> np.ndarray:
    """Indices (into A) of the k nearest donors for every recipient, shape (n_b, k)."""
    nn = NearestNeighbors(n_neighbors=min(k, len(za))).fit(za)
    return nn.kneighbors(zb, return_distance=False)


def match(
    za: np.ndarray,
    zb: np.ndarray,
    ya: np.ndarray,
    k: int = 1,
    mode: str = "mean",
    rng: np.random.Generator | None = None,
    strata_a: np.ndarray | None = None,
    strata_b: np.ndarray | None = None,
) -> np.ndarray:
    """Fused Y for recipients.

    ``mode="mean"`` averages the k donors (smooth, shrinks spread). ``mode="random"``
    takes one of the k donors at random, so recipients get real observed values and
    the distribution is kept. With strata, donors come only from the recipient's own
    stratum (exact match on, e.g., sex × age group × weekend).
    """
    rng = rng or np.random.default_rng(0)
    out = np.empty(len(zb))
    if strata_a is None:
        groups = [(np.arange(len(za)), np.arange(len(zb)))]
    else:
        groups = []
        for s in np.unique(strata_b):
            ia, ib = np.flatnonzero(strata_a == s), np.flatnonzero(strata_b == s)
            if len(ia) == 0:
                raise ValueError(f"stratum {s!r} has recipients but no donors")
            groups.append((ia, ib))
    for ia, ib in groups:
        idx = knn_donors(za[ia], zb[ib], k)
        vals = ya[ia][idx]
        if mode == "mean":
            out[ib] = vals.mean(axis=1)
        elif mode == "random":
            out[ib] = vals[np.arange(len(ib)), rng.integers(0, vals.shape[1], len(ib))]
        else:
            raise ValueError(f"unknown mode {mode!r}")
    return out


# ---------------------------------------------------------------------------
# Fusion methods: (panel A, panel B, rng) -> fused Y for B
# ---------------------------------------------------------------------------

Fuser = Callable[[pd.DataFrame, pd.DataFrame, np.random.Generator], np.ndarray]


def _strata(df: pd.DataFrame) -> np.ndarray:
    return df[list(STRATA)].astype(str).agg("|".join, axis=1).to_numpy()


def random_hot_deck(a, b, rng):
    return rng.choice(a[Y].to_numpy(), size=len(b), replace=True)


def cell_mean(a, b, rng):
    means = a.groupby(list(STRATA), observed=True)[Y].mean()
    keys = pd.MultiIndex.from_frame(b[list(STRATA)])
    return means.reindex(keys).fillna(a[Y].mean()).to_numpy()


def knn_fuser(k: int, mode: str, variance: float | None, strata: bool = False) -> Fuser:
    def fuse(a, b, rng):
        # Encode A and B together so both get identical one-hot columns, then fit the
        # scaler and PCA on donors only.
        x = common_variables(pd.concat([a, b]))
        xa, xb = x.iloc[: len(a)], x.iloc[len(a) :]
        space = MatchingSpace(variance).fit(xa)
        za, zb = space.transform(xa), space.transform(xb)
        kw = {"strata_a": _strata(a), "strata_b": _strata(b)} if strata else {}
        return match(za, zb, a[Y].to_numpy(float), k=k, mode=mode, rng=rng, **kw)

    return fuse


METHODS: dict[str, Fuser] = {
    "Random hot-deck": random_hot_deck,
    "Cell mean (sex×age×weekend)": cell_mean,
    "KNN k=1, no PCA": knn_fuser(1, "mean", None),
    "KNN k=1, PCA": knn_fuser(1, "mean", 0.9),
    "KNN k=5 mean, PCA": knn_fuser(5, "mean", 0.9),
    "KNN k=5 random donor, PCA": knn_fuser(5, "random", 0.9),
    "KNN k=5 random donor, PCA + strata": knn_fuser(5, "random", 0.9, strata=True),
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(b: pd.DataFrame, fused: np.ndarray) -> dict[str, float]:
    """Compare fused vs true TV for Panel B: unit accuracy, distribution, population level."""
    true = b[Y].to_numpy(float)
    w = b[WEIGHT].to_numpy(float)
    return {
        "rmse": float(np.sqrt(np.mean((fused - true) ** 2))),
        "mae": float(np.mean(np.abs(fused - true))),
        "ks": float(ks_2samp(fused, true).statistic),
        "wasserstein": float(wasserstein_distance(fused, true)),
        "mean_bias": float(np.average(fused, weights=w) - np.average(true, weights=w)),
        "reach_fused": float(np.average(fused > 0, weights=w)),
        "reach_true": float(np.average(true > 0, weights=w)),
        "corr_age_fused": float(np.corrcoef(fused, b["TEAGE"])[0, 1]),
        "corr_age_true": float(np.corrcoef(true, b["TEAGE"])[0, 1]),
    }


def cia_check(b: pd.DataFrame, fused: np.ndarray, others: Sequence[str]) -> pd.DataFrame:
    """Correlation of TV with variables *outside* the matching set, true vs fused.

    Under conditional independence the fused correlations shrink toward what X alone
    can carry. This is the known blind spot of statistical matching.
    """
    true = b[Y].to_numpy(float)
    rows = [
        {"variable": v, "corr_true": np.corrcoef(true, b[v])[0, 1],
         "corr_fused": np.corrcoef(fused, b[v])[0, 1]}
        for v in others
    ]  # fmt: skip
    return pd.DataFrame(rows)


def run_fusion_experiment(
    df: pd.DataFrame,
    splits: Sequence[str] = ("random", "year"),
    seeds: Sequence[int] = range(5),
    methods: Mapping[str, Fuser] | None = None,
) -> pd.DataFrame:
    """One row per (split, seed, method). The year split is deterministic, so it runs once."""
    methods = METHODS if methods is None else methods
    rows = []
    for split in splits:
        for seed in seeds if split == "random" else seeds[:1]:
            a, b = split_panels(df, split, seed)
            for name, fn in methods.items():
                fused = fn(a, b, np.random.default_rng(seed))
                rows.append({"split": split, "seed": seed, "method": name,
                             "n_a": len(a), "n_b": len(b), **evaluate(b, fused)})  # fmt: skip
    return pd.DataFrame(rows)
