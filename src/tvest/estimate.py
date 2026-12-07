"""Design-based estimation: weighted means with successive-difference replicate SEs.

ATUS ships 160 replicate final weights per respondent. For any statistic θ,

    Var(θ̂) = 4/160 · Σ_r (θ̂_r − θ̂)²

where θ̂_r is the statistic recomputed with replicate weight r (ATUS User's Guide §7.5).
Domain (subgroup) means use the same formula with weights restricted to the domain.

The analysis table is ~26k rows, so estimation runs in pandas/numpy after Spark
has done the integration.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

N_REPLICATES = 160
SDR_FACTOR = 4 / N_REPLICATES
REP_PREFIX = "FINLWGT"
WEIGHT = "TUFINLWGT"


def rep_columns(df: pd.DataFrame) -> list[str]:
    cols = [c for c in df.columns if c.startswith(REP_PREFIX) and c[len(REP_PREFIX) :].isdigit()]
    if len(cols) != N_REPLICATES:
        raise ValueError(f"expected {N_REPLICATES} replicate weight columns, found {len(cols)}")
    return sorted(cols)


def load_analysis(processed_dir: Path | str, with_replicates: bool = True) -> pd.DataFrame:
    """Analysis table (+ replicate weights) as one pandas frame, one row per respondent."""
    processed_dir = Path(processed_dir)
    df = pd.read_parquet(processed_dir / "atus_analysis")
    df["year"] = df["year"].astype(int)
    if with_replicates:
        reps = pd.read_parquet(processed_dir / "atus_repwgts")
        df = df.merge(reps, on="TUCASEID", how="left", validate="one_to_one")
        if df[rep_columns(df)].isna().any().any():
            raise ValueError("some respondents have no replicate weights")
    return df


def weighted_mean(y: np.ndarray, w: np.ndarray) -> float:
    y, w = np.asarray(y, float), np.asarray(w, float)
    return float(np.sum(w * y) / np.sum(w))


def replicate_means(y: np.ndarray, rep_w: np.ndarray) -> np.ndarray:
    """θ̂_r for every replicate: rep_w is (n, R), returns (R,)."""
    y, rep_w = np.asarray(y, float), np.asarray(rep_w, float)
    return (rep_w.T @ y) / rep_w.sum(axis=0)


def sdr_variance(theta: float, theta_r: np.ndarray, factor: float = SDR_FACTOR) -> float:
    return float(factor * np.sum((np.asarray(theta_r) - theta) ** 2))


def estimate_mean(
    df: pd.DataFrame, y: str = "tv_min", weight: str = WEIGHT, z: float = 1.96
) -> dict[str, float]:
    """Weighted mean of ``y`` with replicate SE, 95% CI, CV and sample size."""
    theta = weighted_mean(df[y], df[weight])
    se = float(np.sqrt(sdr_variance(theta, replicate_means(df[y], df[rep_columns(df)]))))
    return {
        "n": len(df),
        "estimate": theta,
        "se": se,
        "ci_low": theta - z * se,
        "ci_high": theta + z * se,
        "cv": se / theta if theta else np.nan,
    }


def domain_estimates(
    df: pd.DataFrame, by: str | Sequence[str], y: str = "tv_min", weight: str = WEIGHT
) -> pd.DataFrame:
    """One row per domain with n, estimate, se, ci_low, ci_high, cv."""
    by = [by] if isinstance(by, str) else list(by)
    rows = [
        {**dict(zip(by, key if isinstance(key, tuple) else (key,), strict=True)),
         **estimate_mean(g, y, weight)}
        for key, g in df.groupby(by, observed=True, sort=True)
    ]  # fmt: skip
    return pd.DataFrame(rows)


def weighted_share(df: pd.DataFrame, by: str, weight: str = WEIGHT) -> pd.Series:
    """Population share of each category of ``by`` (sums to 1)."""
    s = df.groupby(by, observed=True)[weight].sum()
    return s / s.sum()
