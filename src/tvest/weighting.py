"""Volunteer-panel simulation and bias correction by raking (iterative proportional fitting).

Setup
-----
The full ATUS sample, weighted by TUFINLWGT, plays the *population*. Its weighted
mean TV time is the truth θ.

A *volunteer panel* is drawn by Poisson sampling with inclusion probability

    π_i ∝ w_i · exp(η_i),     η_i = β_age · z_age,i + β_inc · z_inc,i

Without skew (β = 0) the panel is self-representing, because drawing ∝ w_i undoes the
ATUS design, and its unweighted mean is unbiased for θ. With β > 0, older and
higher-income people are over-represented, like an opt-in panel.

The panel members start with equal weights. Raking adjusts them until weighted
panel totals match population totals on chosen margins.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

WEIGHT = "TUFINLWGT"

# ---------------------------------------------------------------------------
# Population margins and the skewed panel
# ---------------------------------------------------------------------------


def population_margins(
    pop: pd.DataFrame, variables: Sequence[str], weight: str = WEIGHT, scale: float = 1.0
) -> dict[str, pd.Series]:
    """Weighted population totals for each raking variable (× ``scale``)."""
    return {v: pop.groupby(v, observed=True)[weight].sum() * scale for v in variables}


def _zscore(x: pd.Series) -> np.ndarray:
    x = x.astype(float)
    return ((x - x.mean()) / x.std()).to_numpy()


def selection_propensity(
    pop: pd.DataFrame, beta_age: float, beta_income: float, beta_weekend: float = 0.0
) -> np.ndarray:
    """exp(η): the relative willingness of each person to join the panel."""
    eta = beta_age * _zscore(pop["TEAGE"]) + beta_income * _zscore(pop["HEFAMINC"])
    if beta_weekend:
        eta = eta + beta_weekend * pop["weekend"].astype(float).to_numpy()
    return np.exp(eta)


def draw_panel(
    pop: pd.DataFrame,
    n: int,
    rng: np.random.Generator,
    beta_age: float = 0.0,
    beta_income: float = 0.0,
    beta_weekend: float = 0.0,
    weight: str = WEIGHT,
) -> pd.DataFrame:
    """Poisson-sample an expected ``n`` panelists with π ∝ w · exp(η), capped at 1."""
    size = pop[weight].to_numpy() * selection_propensity(pop, beta_age, beta_income, beta_weekend)
    pi = np.minimum(1.0, n * size / size.sum())
    take = rng.random(len(pop)) < pi
    return pop.loc[take].copy()


# ---------------------------------------------------------------------------
# Raking
# ---------------------------------------------------------------------------


@dataclass
class RakeResult:
    weights: np.ndarray
    iterations: int
    converged: bool
    max_rel_error: float
    history: list[float] = field(default_factory=list)


def rake(
    sample: pd.DataFrame,
    margins: Mapping[str, pd.Series],
    base_weights: np.ndarray | None = None,
    max_iter: int = 200,
    tol: float = 1e-8,
) -> RakeResult:
    """Iterative proportional fitting of weights to marginal population totals.

    Each sweep scales the weights so that, one variable at a time, the weighted
    category totals equal the targets. It stops when the largest relative margin
    error is below ``tol``. Every target category must appear in the sample.
    """
    w = np.ones(len(sample)) if base_weights is None else np.asarray(base_weights, float).copy()
    codes, targets = {}, {}
    for var, target in margins.items():
        cat = pd.Categorical(sample[var], categories=target.index)
        if (cat.codes < 0).any():
            raise ValueError(f"{var}: sample has categories missing from the margin")
        counts = np.bincount(cat.codes, minlength=len(target))
        if (counts == 0).any():
            empty = list(target.index[counts == 0])
            raise ValueError(f"{var}: no sample units in categories {empty}; collapse them")
        codes[var], targets[var] = cat.codes, target.to_numpy(float)

    history: list[float] = []
    for it in range(1, max_iter + 1):
        for var in margins:
            current = np.bincount(codes[var], weights=w, minlength=len(targets[var]))
            w *= (targets[var] / current)[codes[var]]
        err = max(
            np.max(np.abs(np.bincount(codes[v], weights=w, minlength=len(targets[v]))
                          / targets[v] - 1))
            for v in margins
        )  # fmt: skip
        history.append(float(err))
        if err < tol:
            return RakeResult(w, it, True, float(err), history)
    return RakeResult(w, max_iter, False, history[-1], history)


def trim_and_rake(
    sample: pd.DataFrame,
    margins: Mapping[str, pd.Series],
    cap_ratio: float = 5.0,
    rounds: int = 10,
    **rake_kw,
) -> RakeResult:
    """Alternate raking and capping weights at ``cap_ratio`` × mean weight.

    Trimming lowers variance (deff) but lets margins drift. Re-raking pulls them
    back, so a few rounds settle near both constraints.
    """
    res = rake(sample, margins, **rake_kw)
    for _ in range(rounds):
        cap = cap_ratio * res.weights.mean()
        if res.weights.max() <= cap * (1 + 1e-9):
            break
        res = rake(sample, margins, base_weights=np.minimum(res.weights, cap), **rake_kw)
    return res


def poststratify(sample: pd.DataFrame, pop_cells: pd.Series, by: Sequence[str]) -> np.ndarray:
    """Cell weighting: every unit in cell c gets N_c / n_c (cells must all be occupied)."""
    keys = pd.MultiIndex.from_frame(sample[list(by)])
    n_c = keys.value_counts()
    missing = pop_cells.index.difference(n_c.index)
    if len(missing):
        raise ValueError(f"empty post-strata: {list(missing)[:5]}")
    return (pop_cells.reindex(keys) / n_c.reindex(keys)).to_numpy()


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


def kish_deff(w: np.ndarray) -> float:
    """Design effect from unequal weighting: n Σw² / (Σw)² = 1 + CV²(w)."""
    w = np.asarray(w, float)
    return float(len(w) * np.sum(w**2) / np.sum(w) ** 2)


def effective_sample_size(w: np.ndarray) -> float:
    return len(w) / kish_deff(w)


def category_shares(df: pd.DataFrame, var: str, w: np.ndarray | None = None) -> pd.Series:
    w = np.ones(len(df)) if w is None else np.asarray(w)
    s = pd.Series(w, index=df.index).groupby(df[var], observed=True).sum()
    return s / s.sum()


def max_share_gap(
    df: pd.DataFrame, pop: pd.DataFrame, var: str, w: np.ndarray | None = None
) -> float:
    """Largest absolute gap (percentage points) between panel and population shares."""
    target = category_shares(pop, var, pop[WEIGHT].to_numpy())
    got = category_shares(df, var, w).reindex(target.index, fill_value=0)
    return float(np.max(np.abs(got - target)) * 100)


# ---------------------------------------------------------------------------
# Experiment
# ---------------------------------------------------------------------------

RAKE_BASE = ("age_grp", "sex", "region")


def estimators(
    panel: pd.DataFrame, pop: pd.DataFrame, y: str = "tv_min", cap_ratio: float = 5.0
) -> dict[str, tuple[float, float]]:
    """(estimate, Kish deff) for each weighting scheme applied to one panel."""
    base = population_margins(pop, RAKE_BASE)
    plus_inc = {**base, **population_margins(pop, ["income_band"])}
    cells = pop.groupby(["age_grp", "sex"], observed=True)[WEIGHT].sum()
    yv = panel[y].to_numpy(float)

    def est(w):
        return float(np.sum(w * yv) / np.sum(w)), kish_deff(w)

    return {
        "Unweighted": (float(yv.mean()), 1.0),
        "Post-strat age×sex": est(poststratify(panel, cells, ["age_grp", "sex"])),
        "Rake age+sex+region": est(rake(panel, base).weights),
        "Rake +income": est(rake(panel, plus_inc).weights),
        "Rake +income, trimmed": est(trim_and_rake(panel, plus_inc, cap_ratio).weights),
    }


def run_bias_experiment(
    pop: pd.DataFrame,
    scenarios: Mapping[str, Mapping[str, float]],
    n: int = 3000,
    reps: int = 200,
    seed: int = 2024,
    y: str = "tv_min",
) -> pd.DataFrame:
    """Monte Carlo over panel draws: one row per (scenario, rep, estimator)."""
    truth = float(np.average(pop[y], weights=pop[WEIGHT]))
    rng = np.random.default_rng(seed)
    rows = []
    for scen, betas in scenarios.items():
        for r in range(reps):
            panel = draw_panel(pop, n, rng, **betas)
            for name, (value, deff) in estimators(panel, pop, y).items():
                rows.append(
                    {"scenario": scen, "rep": r, "estimator": name, "n": len(panel),
                     "estimate": value, "error": value - truth, "deff": deff}
                )  # fmt: skip
    out = pd.DataFrame(rows)
    out.attrs["truth"] = truth
    return out


def summarise_experiment(results: pd.DataFrame) -> pd.DataFrame:
    """Bias, SD, RMSE, % of unweighted bias removed and mean deff per scenario × estimator."""
    g = results.groupby(["scenario", "estimator"], sort=False)
    out = g.agg(
        bias=("error", "mean"),
        sd=("estimate", "std"),
        rmse=("error", lambda e: float(np.sqrt(np.mean(e**2)))),
        deff=("deff", "mean"),
        n=("n", "mean"),
    ).reset_index()
    unweighted = out[out.estimator == "Unweighted"].set_index("scenario")["bias"]
    ub = out.scenario.map(unweighted)
    out["bias_removed_pct"] = np.where(ub.abs() > 1, 100 * (1 - out.bias.abs() / ub.abs()), np.nan)
    out["ess"] = out.n / out.deff
    return out
