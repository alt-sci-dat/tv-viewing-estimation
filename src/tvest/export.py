"""Tidy CSV extracts for the Tableau Public dashboard.

Every file is small, has human-readable labels plus an ``*_order`` column for sorting,
and reports TV time in hours/day with 95% CIs from replicate weights. Tableau Public
accepts CSV directly, and state postal codes are geocoded to a filled map automatically.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from tvest.estimate import domain_estimates, estimate_mean
from tvest.features import AGE_BINS, DAY_NAMES
from tvest.releases import period_label

AGE_ORDER = [f"{lo}-{hi}" if hi < 85 else f"{lo}+" for lo, hi in AGE_BINS]
DAY_ORDER = [DAY_NAMES[i] for i in (2, 3, 4, 5, 6, 7, 1)]  # Mon..Sun
STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma",
    "OR": "Oregon", "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin",
    "WY": "Wyoming",
}  # fmt: skip
ESTIMATOR_ORDER = [
    "Unweighted", "Post-strat age×sex", "Rake age+sex+region", "Rake +income",
    "Rake +income, trimmed",
]  # fmt: skip
SCENARIO_ORDER = ["Control (no skew)", "Older", "Older + higher-income", "Higher-income"]


def _hours(est: pd.DataFrame) -> pd.DataFrame:
    out = est.copy()
    for c in ("estimate", "ci_low", "ci_high", "se"):
        out[f"{c}_hours"] = (out[c] / 60).round(4)
    out["cv"] = out["cv"].round(4)
    return out.drop(columns=["estimate", "ci_low", "ci_high", "se"])


POOLED = "Pooled"  # stable label, so dashboard filters and sorts survive a data refresh


def kpis(df: pd.DataFrame) -> pd.DataFrame:
    years = sorted(int(y) for y in df.year.unique())
    rows = [{"scope": POOLED, "period": period_label(years), **estimate_mean(df)}]
    rows += [{"scope": str(y), "period": str(y), **estimate_mean(g)} for y, g in df.groupby("year")]
    out = _hours(pd.DataFrame(rows))
    out["scope_order"] = range(len(out))
    # Ready-made text for dashboard tiles (Tableau's STR() prints full float precision).
    out["estimate_label"] = out.estimate_hours.map(lambda h: f"{h:.2f} h/day")
    lo, hi = out.ci_low_hours, out.ci_high_hours
    out["ci_label"] = "95% CI " + lo.map("{:.2f}".format) + "–" + hi.map("{:.2f}".format)
    out["detail_label"] = out.period + " · " + out.n.map("{:,} diaries".format)
    return out


def by_age_year(df: pd.DataFrame) -> pd.DataFrame:
    years = sorted(int(y) for y in df.year.unique())
    pooled = domain_estimates(df, "age_grp").assign(year=POOLED, period=period_label(years))
    yearly = domain_estimates(df, ["year", "age_grp"]).astype({"year": str})
    yearly["period"] = yearly.year
    out = _hours(pd.concat([pooled, yearly], ignore_index=True))
    out["age_order"] = out.age_grp.map({a: i for i, a in enumerate(AGE_ORDER)})
    return out.sort_values(["year", "age_order"])


def by_day_age(df: pd.DataFrame) -> pd.DataFrame:
    """Weekday × age group, plus an 'All ages' row per day (for the heatmap and bar views)."""
    all_ages = domain_estimates(df, "day_name").assign(age_grp="All ages")
    cells = domain_estimates(df, ["day_name", "age_grp"])
    out = _hours(pd.concat([all_ages, cells], ignore_index=True))
    out["day_order"] = out.day_name.map({d: i for i, d in enumerate(DAY_ORDER)})
    out["weekend"] = out.day_name.isin(["Sat", "Sun"])
    out["age_order"] = out.age_grp.map({a: i for i, a in enumerate(["All ages", *AGE_ORDER])})
    return out.sort_values(["age_order", "day_order"])


def by_state(state_estimates: pd.DataFrame) -> pd.DataFrame:
    """Long format: one row per state × method, so a parameter can switch the map."""
    s = state_estimates.copy()
    s["state_name"] = s.state.map(STATE_NAMES)
    common = ["state", "state_name", "region", "n", "gamma"]
    direct = s[common].assign(
        method="Direct (survey-weighted)",
        hours=s.direct / 60,
        ci_low_hours=(s.direct - 1.96 * s.se_direct) / 60,
        ci_high_hours=(s.direct + 1.96 * s.se_direct) / 60,
        cv=s.cv_direct,
    )
    model = s[common].assign(
        method="Model-based (Fay–Herriot, benchmarked)",
        hours=s.eblup_benchmarked / 60,
        ci_low_hours=(s.eblup_benchmarked - 1.96 * s.rmse_eblup) / 60,
        ci_high_hours=(s.eblup_benchmarked + 1.96 * s.rmse_eblup) / 60,
        cv=s.cv_eblup,
    )
    out = pd.concat([direct, model], ignore_index=True)
    out["reliability"] = pd.cut(
        out.cv, [0, 0.05, 0.10, 0.30, float("inf")],
        labels=["High (CV ≤ 5%)", "Moderate (5–10%)", "Low (10–30%)", "Unreliable (> 30%)"],
    ).astype(str)  # fmt: skip
    out["small_sample"] = out.n < 100
    return out.round({"hours": 4, "ci_low_hours": 4, "ci_high_hours": 4, "cv": 4, "gamma": 3})


def bias_before_after(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    out["estimator_order"] = out.estimator.map({e: i for i, e in enumerate(ESTIMATOR_ORDER)})
    out["scenario_order"] = out.scenario.map({s: i for i, s in enumerate(SCENARIO_ORDER)})
    out["abs_bias"] = out.bias.abs()
    out["weighted"] = out.estimator != "Unweighted"
    return out.round(3).sort_values(["scenario_order", "estimator_order"])


def write_all(df: pd.DataFrame, reports: Path, out_dir: Path) -> dict[str, int]:
    """Write every extract and return {filename: rows}."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {
        "kpis.csv": kpis(df),
        "tv_by_age_year.csv": by_age_year(df),
        "tv_by_day_age.csv": by_day_age(df),
        "tv_by_state.csv": by_state(pd.read_csv(reports / "sae" / "state_estimates.csv")),
        "bias_before_after.csv": bias_before_after(
            pd.read_csv(reports / "raking" / "tableau_bias_before_after.csv")
        ),
    }
    for name, t in tables.items():
        if t.isna().any().any() and name != "bias_before_after.csv":
            raise ValueError(f"{name} has missing values")
        t.to_csv(out_dir / name, index=False)
    return {k: len(v) for k, v in tables.items()}
