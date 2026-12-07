"""State-level auxiliary covariates for small-area estimation.

Two sources:

* **Census population estimates** (default, no key needed): civilian population by
  state × single year of age × sex (``sc-est2023-agesex-civ.csv``, vintage 2023).
  From it we derive the age structure of each state's 15+ population, which matches
  the ATUS universe. Age is the strongest single driver of TV time.
* **ACS 5-year data profile** (optional): adds income, education, employment and
  broadband. The Census Data API needs a free key; set ``CENSUS_API_KEY``.

Both are cached under ``data/external/`` so the analysis reruns offline.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from tvest.features import AGE_BINS, STATE_ABBR

POPEST_URL = (
    "https://www2.census.gov/programs-surveys/popest/datasets/2020-2023/state/asrh/"
    "sc-est2023-agesex-civ.csv"
)
POPEST_YEAR_COL = "POPEST2022_CIV"  # mid-point of the 2021–2023 ATUS window

ACS_URL = "https://api.census.gov/data/2022/acs/acs5/profile"
ACS_VARIABLES = {
    "DP03_0062E": "median_hh_income",
    "DP02_0068PE": "pct_bachelors_plus",
    "DP03_0004PE": "pct_employed_16plus",
    "DP02_0154PE": "pct_broadband",
}


def _download(url: str, dest: Path, timeout: int = 120) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        dest.write_bytes(resp.content)
    return dest


def age_structure(popest: pd.DataFrame, year_col: str = POPEST_YEAR_COL) -> pd.DataFrame:
    """Age covariates of the civilian 15+ population per state.

    Input rows: STATE (FIPS), SEX (0 = both), AGE (0–85, 85 = 85+, 999 = total).
    """
    p = popest[(popest.SEX == 0) & (popest.AGE <= 85) & (popest.AGE >= 15)]
    p = p[p.STATE.isin(STATE_ABBR)]
    rows = []
    for fips, g in p.groupby("STATE"):
        pop = g.set_index("AGE")[year_col].sort_index()
        total = pop.sum()
        cum = pop.cumsum() / total
        rows.append({
            "fips": fips,
            "state": STATE_ABBR[fips],
            "pop_15plus": total,
            "pct_15_24": 100 * pop.loc[15:24].sum() / total,
            "pct_65plus": 100 * pop.loc[65:].sum() / total,
            "pct_75plus": 100 * pop.loc[75:].sum() / total,
            "median_age_15plus": float(pop.index[np.searchsorted(cum.to_numpy(), 0.5)]),
            **{f"share_{lo}_{hi}": pop.loc[lo:hi].sum() / total for lo, hi in AGE_BINS},
        })  # fmt: skip
    return pd.DataFrame(rows).sort_values("state").reset_index(drop=True)


def fetch_acs(key: str, timeout: int = 60) -> pd.DataFrame:
    params = {"get": ",".join(ACS_VARIABLES), "for": "state:*", "key": key}
    resp = requests.get(ACS_URL, params=params, timeout=timeout, allow_redirects=False)
    if resp.status_code != 200:
        raise RuntimeError(f"Census API returned {resp.status_code}; check CENSUS_API_KEY")
    header, *rows = resp.json()
    df = pd.DataFrame(rows, columns=header).rename(columns=ACS_VARIABLES)
    df["fips"] = df.pop("state").astype(int)
    df = df[df.fips.isin(STATE_ABBR)]
    return df.astype({c: float for c in ACS_VARIABLES.values()})


def load_state_covariates(external_dir: Path | str, refresh: bool = False) -> pd.DataFrame:
    """51 rows (50 states + DC): age structure, plus ACS columns when a key is set."""
    external_dir = Path(external_dir)
    out = external_dir / "state_covariates.csv"
    if out.exists() and not refresh:
        cached = pd.read_csv(out)
        expected = {f"share_{lo}_{hi}" for lo, hi in AGE_BINS}
        if expected <= set(cached.columns):
            return cached  # otherwise the cache predates a schema change: rebuild
    raw = _download(POPEST_URL, external_dir / "raw" / "sc-est2023-agesex-civ.csv")
    cov = age_structure(pd.read_csv(raw, encoding="latin-1"))
    key = os.environ.get("CENSUS_API_KEY")
    if key:
        cov = cov.merge(fetch_acs(key), on="fips", how="left", validate="one_to_one")
    if len(cov) != 51 or cov.isna().any().any():
        raise ValueError("state covariates incomplete")
    cov.to_csv(out, index=False)
    return cov


def age_group_label(lo: int, hi: int) -> str:
    return f"{lo}-{hi}" if hi < 85 else f"{lo}+"


def synthetic_estimate(cov: pd.DataFrame, national_rate: pd.Series) -> pd.Series:
    """Indirect estimate per state: Σ_g (state share of age group g) × (national rate in g).

    ``national_rate`` is indexed by age-group label (``"15-24"`` … ``"75+"``).
    """
    total = 0.0
    for lo, hi in AGE_BINS:
        total = total + cov[f"share_{lo}_{hi}"] * national_rate[age_group_label(lo, hi)]
    return pd.Series(np.asarray(total), index=cov["state"], name="synthetic")
