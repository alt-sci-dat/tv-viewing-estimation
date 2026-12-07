"""Build the integrated ATUS analysis table (Parquet) and run integrity checks.

Usage:
    uv run python scripts/build_analysis_table.py [--years 2021 2022 2023]

Writes:
    data/processed/atus_analysis/       one row per respondent, partitioned by year
    data/processed/atus_repwgts/        TUCASEID + 160 replicate weights
    reports/missingness.csv             null share per cleaned column
    reports/benchmark_check.csv         weighted TV hours/day vs BLS Table 1
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from pyspark.sql import functions as F

from tvest.features import add_features, analysis_columns
from tvest.ingest import (
    MISSING_CODED,
    check_integrity,
    count_rows,
    load_replicate_weights,
    load_respondents,
    missingness,
    weighted_mean,
)
from tvest.spark import get_spark

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
# BLS ATUS news release, Table 1, "Watching TV", hours/day, population 15+.
BLS_TV_HOURS = {2021: 2.86, 2022: 2.79, 2023: 2.67, 2024: 2.60}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", nargs="+", type=int, default=[2021, 2022, 2023])
    years = parser.parse_args().years

    spark = get_spark("tvest-build")
    spark.sparkContext.setLogLevel("WARN")

    resp = add_features(load_respondents(spark, RAW, years))
    table = resp.select(*analysis_columns(resp)).cache()

    stats = check_integrity(table, expected_rows=count_rows(spark, RAW, "atussum", years))
    print(f"integrity ok: {stats}")
    bad_year = table.filter(F.col("year") != F.col("TUYEAR")).count()
    assert bad_year == 0, f"{bad_year} rows where TUCASEID year != TUYEAR"
    off_day = table.filter(F.col("total_min") != 1440).count()
    print(f"diaries not summing to 1440 minutes: {off_day}")

    table.write.mode("overwrite").partitionBy("year").parquet(str(OUT / "atus_analysis"))
    reps = load_replicate_weights(spark, RAW, years)
    assert reps.count() == stats["rows"], "replicate weights do not cover every respondent"
    reps.write.mode("overwrite").parquet(str(OUT / "atus_repwgts"))

    REPORTS.mkdir(exist_ok=True)
    with (REPORTS / "missingness.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["column", "null_count", "null_share"])
        for col, n, share in missingness(table, MISSING_CODED):
            w.writerow([col, n, f"{share:.4f}"])

    rows = (
        table.groupBy("year")
        .agg(F.count("*").alias("n"), (weighted_mean("tv_min") / 60).alias("tv_hours"))
        .orderBy("year")
        .collect()
    )
    with (REPORTS / "benchmark_check.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["year", "n", "tv_hours_ours", "tv_hours_bls", "diff", "within_0.01"])
        for r in rows:
            bls = BLS_TV_HOURS.get(r.year)
            diff = None if bls is None else round(r.tv_hours - bls, 4)
            ok = None if bls is None else abs(r.tv_hours - bls) <= 0.01
            w.writerow([r.year, r.n, f"{r.tv_hours:.4f}", bls, diff, ok])
            print(f"{r.year}: n={r.n} ours={r.tv_hours:.3f} h  BLS={bls}  diff={diff}  ok={ok}")
    spark.stop()


if __name__ == "__main__":
    main()
