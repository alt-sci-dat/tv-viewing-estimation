import numpy as np
import pandas as pd
import pytest

from tvest.export import STATE_NAMES, bias_before_after, by_day_age, by_state
from tvest.features import STATE_ABBR


def test_state_names_cover_every_fips_state():
    assert set(STATE_NAMES) == set(STATE_ABBR.values())


def test_by_state_long_format_and_reliability():
    s = pd.DataFrame({
        "state": ["AK", "CA"], "region": ["West", "West"], "n": [59, 2367],
        "gamma": [0.1, 0.8], "direct": [144.0, 152.0], "se_direct": [27.0, 4.0],
        "eblup_benchmarked": [134.0, 151.0], "rmse_eblup": [10.0, 3.6],
        "cv_direct": [0.1875, 0.026], "cv_eblup": [0.075, 0.024],
    })  # fmt: skip
    out = by_state(s)
    assert len(out) == 4 and out.method.nunique() == 2
    ak = out[(out.state == "AK") & out.method.str.startswith("Direct")].iloc[0]
    assert ak.state_name == "Alaska" and ak.small_sample
    assert ak.hours == pytest.approx(2.4)
    assert ak.ci_low_hours == pytest.approx((144 - 1.96 * 27) / 60, abs=1e-4)
    assert ak.reliability == "Low (10–30%)"


def test_by_day_age_orders_monday_first():
    rng = np.random.default_rng(0)
    n = 400
    df = pd.DataFrame({
        "day_name": rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], n),
        "age_grp": rng.choice(["15-24", "75+"], n),
        "tv_min": rng.integers(0, 600, n).astype(float),
        "TUFINLWGT": rng.uniform(1, 2, n),
    })  # fmt: skip
    for r in range(1, 161):
        df[f"FINLWGT{r:03d}"] = df.TUFINLWGT * rng.uniform(0.9, 1.1, n)
    out = by_day_age(df)
    first = out[out.age_grp == "All ages"].day_name.tolist()
    assert first == ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    assert out[out.day_name == "Sun"].weekend.all()


def test_bias_before_after_orders_estimators():
    summary = pd.DataFrame({
        "scenario": ["Older", "Older"], "estimator": ["Rake +income", "Unweighted"],
        "bias": [0.9, 47.2], "rmse": [3.8, 47.3], "deff": [1.9, 1.0], "ess": [1580, 2990],
        "bias_removed_pct": [98.1, np.nan], "truth_min": [166.4, 166.4],
    })  # fmt: skip
    out = bias_before_after(summary)
    assert out.estimator.tolist() == ["Unweighted", "Rake +income"]
    assert out.weighted.tolist() == [False, True]


def test_kpi_labels_are_rounded_text():
    from tvest.export import kpis

    rng = np.random.default_rng(1)
    n = 300
    df = pd.DataFrame({"year": rng.choice([2021, 2022], n),
                       "tv_min": rng.integers(0, 600, n).astype(float),
                       "TUFINLWGT": rng.uniform(1, 2, n)})  # fmt: skip
    for r in range(1, 161):
        df[f"FINLWGT{r:03d}"] = df.TUFINLWGT * rng.uniform(0.9, 1.1, n)
    out = kpis(df)
    assert out.estimate_label.str.fullmatch(r"\d\.\d\d h/day").all()
    assert out.ci_label.str.fullmatch(r"95% CI \d\.\d\d–\d\.\d\d").all()


def test_pooled_label_is_stable_and_period_comes_from_data():
    from tvest.export import POOLED, by_age_year, kpis

    rng = np.random.default_rng(2)
    n = 400
    df = pd.DataFrame({"year": rng.choice([2023, 2024, 2025], n),
                       "age_grp": rng.choice(["15-24", "75+"], n),
                       "tv_min": rng.integers(0, 600, n).astype(float),
                       "TUFINLWGT": rng.uniform(1, 2, n)})  # fmt: skip
    for r in range(1, 161):
        df[f"FINLWGT{r:03d}"] = df.TUFINLWGT * rng.uniform(0.9, 1.1, n)
    k = kpis(df)
    assert k.scope.tolist() == [POOLED, "2023", "2024", "2025"]
    assert k.period.iloc[0] == "2023–2025"
    assert k.detail_label.iloc[0] == f"2023–2025 · {n} diaries"
    a = by_age_year(df)
    assert set(a[a.year == POOLED].period) == {"2023–2025"}
