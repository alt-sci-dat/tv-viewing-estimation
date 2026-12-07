import pytest
from pyspark.sql import functions as F
from pyspark.testing import assertDataFrameEqual

from tvest.spark import SUPPORTED_JAVA, _java_major, ensure_supported_java


def test_selects_supported_java():
    assert _java_major(ensure_supported_java()) in SUPPORTED_JAVA


@pytest.mark.spark
def test_weighted_mean_and_join(spark):
    """A toy version of the core pattern: join on the case ID, then take a weighted mean."""
    summ = spark.createDataFrame(
        [(1, 100, 20, 2.0), (2, 0, 0, 1.0), (3, 60, 0, 1.0)],
        "TUCASEID long, t120303 int, t120304 int, TUFINLWGT double",
    )
    cps = spark.createDataFrame(
        [(1, 1, 6), (1, 2, 6), (2, 1, 36), (3, 1, 48)],
        "TUCASEID long, TULINENO int, GESTFIPS int",
    )
    joined = summ.join(cps.filter(F.col("TULINENO") == 1), "TUCASEID")
    assert joined.count() == summ.count()

    row = joined.select(
        (
            F.sum((F.col("t120303") + F.col("t120304")) * F.col("TUFINLWGT")) / F.sum("TUFINLWGT")
        ).alias("tv")
    ).first()
    assert row.tv == pytest.approx((120 * 2 + 0 + 60) / 4)

    assertDataFrameEqual(
        joined.select("TUCASEID", "GESTFIPS"),
        spark.createDataFrame([(1, 6), (2, 36), (3, 48)], "TUCASEID long, GESTFIPS int"),
    )
