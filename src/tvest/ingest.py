"""Load, clean and join the ATUS respondent, activity-summary and CPS files in Spark.

Grain of every output row: one ATUS respondent (one diary day).

    atussum (TUCASEID)                       activity minutes + basic demographics
      ⋈ atusresp (TUCASEID, TULINENO = 1)    year, month, household size
      ⋈ atuscps  (TUCASEID, TULINENO = 1)    state, region, family income
      ∪ years

atuscps also holds household members and sampled non-respondents, so it is
filtered to line 1 and inner-joined: the result keeps exactly the atussum rows.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import reduce
from pathlib import Path

from pyspark.sql import Column, DataFrame, SparkSession
from pyspark.sql import functions as F

ACTIVITY_COL = re.compile(r"^t\d{6}$")

# Columns kept from each file (besides activity minutes), with their Spark types.
SUM_COLS: dict[str, str] = {
    "TUCASEID": "bigint",
    "TUFINLWGT": "double",
    "TEAGE": "int",
    "TESEX": "int",
    "PEEDUCA": "int",
    "PTDTRACE": "int",
    "PEHSPNON": "int",
    "GTMETSTA": "int",
    "TELFS": "int",
    "TEHRUSLT": "int",
    "TRCHILDNUM": "int",
    "TUDIARYDAY": "int",
    "TRHOLIDAY": "int",
}
RESP_COLS: dict[str, str] = {
    "TUCASEID": "bigint",
    "TULINENO": "int",
    "TUYEAR": "int",
    "TUMONTH": "int",
    "TRNUMHOU": "int",
}
CPS_COLS: dict[str, str] = {
    "TUCASEID": "bigint",
    "TULINENO": "int",
    "GESTFIPS": "int",
    "GEREG": "int",
    "HEFAMINC": "int",
}
# Demographic codes where negative values mean blank / don't know / refused / varies.
MISSING_CODED: tuple[str, ...] = (
    "TEAGE",
    "TESEX",
    "PEEDUCA",
    "PTDTRACE",
    "PEHSPNON",
    "GTMETSTA",
    "TELFS",
    "TEHRUSLT",
    "TRCHILDNUM",
    "TRNUMHOU",
    "GESTFIPS",
    "GEREG",
    "HEFAMINC",
)


def raw_path(raw_dir: Path | str, name: str, year: int) -> str:
    return str(Path(raw_dir) / str(year) / f"{name}_{year}.dat")


def read_raw(spark: SparkSession, path: str) -> DataFrame:
    """Read a BLS .dat (CSV with header) with every column as string; casting is explicit."""
    return spark.read.option("header", True).option("inferSchema", False).csv(path)


def select_typed(df: DataFrame, cols: dict[str, str], activity: bool = False) -> DataFrame:
    """Select ``cols`` cast to their declared types (plus activity minutes as int)."""
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"columns not found in source file: {missing}")
    exprs = [F.col(c).cast(t).alias(c) for c, t in cols.items()]
    if activity:
        exprs += [F.col(c).cast("int").alias(c) for c in df.columns if ACTIVITY_COL.match(c)]
    return df.select(*exprs)


def clean_missing(df: DataFrame, cols: Iterable[str] = MISSING_CODED) -> DataFrame:
    """Replace negative ATUS/CPS reserve codes (-1, -2, -3, -4 ...) with null."""
    present = [c for c in cols if c in df.columns]
    return df.withColumns({c: F.when(F.col(c) < 0, None).otherwise(F.col(c)) for c in present})


def join_year(summ: DataFrame, resp: DataFrame, cps: DataFrame) -> DataFrame:
    """Join one year's typed files to one row per respondent."""
    resp1 = resp.filter(F.col("TULINENO") == 1).drop("TULINENO")
    cps1 = cps.filter(F.col("TULINENO") == 1).drop("TULINENO")
    return summ.join(resp1, "TUCASEID", "inner").join(cps1, "TUCASEID", "inner")


def load_year(spark: SparkSession, raw_dir: Path | str, year: int) -> DataFrame:
    summ = select_typed(read_raw(spark, raw_path(raw_dir, "atussum", year)), SUM_COLS, True)
    resp = select_typed(read_raw(spark, raw_path(raw_dir, "atusresp", year)), RESP_COLS)
    cps = select_typed(read_raw(spark, raw_path(raw_dir, "atuscps", year)), CPS_COLS)
    return join_year(summ, resp, cps)


def union_years(frames: Iterable[DataFrame]) -> DataFrame:
    """Union by name; activity codes absent in a year are 0 minutes, not missing."""
    df = reduce(lambda a, b: a.unionByName(b, allowMissingColumns=True), frames)
    acts = [c for c in df.columns if ACTIVITY_COL.match(c)]
    return df.fillna(0, subset=acts)


def load_respondents(
    spark: SparkSession, raw_dir: Path | str, years: Iterable[int] = (2021, 2022, 2023)
) -> DataFrame:
    """Integrated, cleaned respondent table for ``years`` (activity columns included)."""
    return clean_missing(union_years(load_year(spark, raw_dir, y) for y in years))


def load_replicate_weights(
    spark: SparkSession, raw_dir: Path | str, years: Iterable[int] = (2021, 2022, 2023)
) -> DataFrame:
    """TUCASEID plus the 160 replicate final weights FINLWGT001..FINLWGT160."""
    frames = []
    for y in years:
        raw = read_raw(spark, raw_path(raw_dir, "atuswgts", y))
        rep = [c for c in raw.columns if re.fullmatch(r"FINLWGT\d{3}", c)]
        if len(rep) != 160:
            raise ValueError(f"{y}: expected 160 replicate weights, found {len(rep)}")
        frames.append(
            raw.select(F.col("TUCASEID").cast("bigint"), *[F.col(c).cast("double") for c in rep])
        )
    return reduce(lambda a, b: a.unionByName(b), frames)


def check_integrity(df: DataFrame, expected_rows: int | None = None) -> dict[str, int]:
    """Fail loudly if the join changed the grain or lost weights."""
    stats = df.agg(
        F.count("*").alias("rows"),
        F.countDistinct("TUCASEID").alias("cases"),
        F.sum(F.col("TUFINLWGT").isNull().cast("int")).alias("null_weights"),
    ).first()
    out = stats.asDict()
    if out["rows"] != out["cases"]:
        raise AssertionError(f"duplicate TUCASEID after join: {out}")
    if out["null_weights"]:
        raise AssertionError(f"respondents without a weight: {out}")
    if expected_rows is not None and out["rows"] != expected_rows:
        raise AssertionError(f"expected {expected_rows} rows, got {out['rows']}")
    return out


def missingness(df: DataFrame, cols: Iterable[str]) -> list[tuple[str, int, float]]:
    """(column, null count, null share) for ``cols``."""
    cols = [c for c in cols if c in df.columns]
    row = df.agg(
        F.count("*").alias("_n"), *[F.sum(F.col(c).isNull().cast("int")).alias(c) for c in cols]
    ).first()
    n = row["_n"]
    return [(c, int(row[c]), row[c] / n) for c in cols]


def count_rows(spark: SparkSession, raw_dir: Path | str, name: str, years: Iterable[int]) -> int:
    return sum(read_raw(spark, raw_path(raw_dir, name, y)).count() for y in years)


def weighted_mean(value: Column | str, weight: Column | str = "TUFINLWGT") -> Column:
    value = F.col(value) if isinstance(value, str) else value
    weight = F.col(weight) if isinstance(weight, str) else weight
    return F.sum(value * weight) / F.sum(weight)
