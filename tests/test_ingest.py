"""Ingestion tests on a tiny synthetic ATUS layout written to tmp_path."""

import csv

import pytest
from pyspark.sql import functions as F

from tvest.ingest import (
    check_integrity,
    clean_missing,
    load_replicate_weights,
    load_respondents,
    missingness,
    weighted_mean,
)

pytestmark = pytest.mark.spark

SUM_BASE = dict(
    TEAGE=40, TESEX=1, PEEDUCA=39, PTDTRACE=1, PEHSPNON=2, GTMETSTA=1,
    TELFS=1, TEHRUSLT=40, TRCHILDNUM=0, TUDIARYDAY=2, TRHOLIDAY=0,
)  # fmt: skip


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


@pytest.fixture
def raw_dir(tmp_path):
    """Two years; 2022 lacks activity code t130101 (as real years differ in columns)."""
    for year, cases in ((2021, (20210101000001, 20210101000002)), (2022, (20220101000003,))):
        sums, resps, cps, wgts = [], [], [], []
        for i, case in enumerate(cases):
            acts = {"t010101": 480, "t120303": 120 + i, "t120304": 0}
            if year == 2021:
                acts["t130101"] = 30
            acts["t050101"] = 1440 - sum(acts.values())
            sums.append({"TUCASEID": case, "TUFINLWGT": 1000.0 * (i + 1), **SUM_BASE, **acts})
            resps.append(
                {"TUCASEID": case, "TULINENO": 1, "TUYEAR": year, "TUMONTH": 1, "TRNUMHOU": 2}
            )
            # line 1 = respondent, line 2 = spouse (must not duplicate rows)
            for line in (1, 2):
                cps.append(
                    {"TUCASEID": case, "TULINENO": line, "GESTFIPS": 6, "GEREG": 4,
                     "HEFAMINC": -3 if i == 0 else 12}
                )  # fmt: skip
            wgts.append({"TUCASEID": case, **{f"FINLWGT{r:03d}": 1.0 for r in range(1, 161)}})
        # a sampled non-respondent present only in the CPS file
        cps.append({"TUCASEID": case + 100, "TULINENO": 1, "GESTFIPS": 6, "GEREG": 4,
                    "HEFAMINC": 5})  # fmt: skip
        for name, rows in (("atussum", sums), ("atusresp", resps), ("atuscps", cps),
                           ("atuswgts", wgts)):  # fmt: skip
            _write(tmp_path / str(year) / f"{name}_{year}.dat", rows)
    return tmp_path


def test_join_keeps_one_row_per_respondent(spark, raw_dir):
    df = load_respondents(spark, raw_dir, years=(2021, 2022))
    assert check_integrity(df, expected_rows=3)["rows"] == 3


def test_missing_years_activity_is_zero_not_null(spark, raw_dir):
    df = load_respondents(spark, raw_dir, years=(2021, 2022))
    row = df.filter(F.col("TUCASEID") == 20220101000003).first()
    assert row.t130101 == 0


def test_negative_codes_become_null(spark, raw_dir):
    df = load_respondents(spark, raw_dir, years=(2021, 2022))
    stats = dict((c, n) for c, n, _ in missingness(df, ["HEFAMINC", "TEAGE"]))
    assert stats == {"HEFAMINC": 2, "TEAGE": 0}


def test_clean_missing_leaves_valid_codes(spark):
    df = spark.createDataFrame([(-1,), (-2,), (-3,), (-4,), (0,), (16,)], "HEFAMINC int")
    got = [r.HEFAMINC for r in clean_missing(df).collect()]
    assert got == [None, None, None, None, 0, 16]


def test_check_integrity_detects_duplicates(spark):
    df = spark.createDataFrame([(1, 1.0), (1, 2.0)], "TUCASEID long, TUFINLWGT double")
    with pytest.raises(AssertionError, match="duplicate"):
        check_integrity(df)


def test_replicate_weights_cover_all_cases(spark, raw_dir):
    reps = load_replicate_weights(spark, raw_dir, years=(2021, 2022))
    assert reps.count() == 3 and len(reps.columns) == 161


def test_weighted_mean(spark):
    df = spark.createDataFrame([(100.0, 1.0), (200.0, 3.0)], "x double, TUFINLWGT double")
    assert df.select(weighted_mean("x")).first()[0] == pytest.approx(175.0)
