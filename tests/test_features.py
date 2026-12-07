import pytest

from tvest.features import add_features, analysis_columns

pytestmark = pytest.mark.spark

COLS = (
    "TUCASEID long, TEAGE int, TESEX int, PEEDUCA int, PTDTRACE int, PEHSPNON int, "
    "GTMETSTA int, TELFS int, TRCHILDNUM int, TUDIARYDAY int, TRHOLIDAY int, GEREG int, "
    "GESTFIPS int, HEFAMINC int, t010101 int, t010201 int, t050101 int, t120101 int, "
    "t120303 int, t120304 int"
)


@pytest.fixture
def df(spark):
    rows = [
        # Sat, age 15, Hispanic, low income
        (20230101000001, 15, 2, 38, 1, 1, 1, 5, 0, 7, 0, 3, 48, 3, 500, 40, 0, 60, 200, 10),
        # Wed holiday, age 85, Black NH, top income
        (20230101000002, 85, 1, 46, 2, 2, 2, 1, 2, 4, 1, 1, 11, 16, 480, 0, 480, 0, 120, 0),
    ]
    return add_features(spark.createDataFrame(rows, COLS))


def test_target_and_calendar(df):
    a, b = df.orderBy("TUCASEID").collect()
    assert (a.tv_min, b.tv_min) == (210, 120)
    assert (a.year, a.day_name, a.weekend) == (2023, "Sat", True)
    assert (b.day_name, b.weekend) == ("Wed", True)  # holiday counts as weekend


def test_demographic_labels(df):
    a, b = df.orderBy("TUCASEID").collect()
    assert (a.age_grp, b.age_grp) == ("15-24", "75+")
    assert (a.race_eth, b.race_eth) == ("Hispanic", "Black NH")
    assert (a.income_band, b.income_band) == ("<$25k", "$150k+")
    assert (a.educ_band, b.educ_band) == ("Less than HS", "Advanced degree")
    assert (a.state, b.state, a.region) == ("TX", "DC", "South")
    assert (a.labor_force, a.employed, b.employed) == ("Not in labor force", False, True)


def test_activity_groups_exclude_tv(df):
    a = df.orderBy("TUCASEID").first()
    assert a.sleep_min == 500
    assert a.personal_care_min == 540
    assert a.leisure_non_tv_min == 60  # t120101 only; TV removed
    assert a.total_min == 810


def test_analysis_columns_drop_raw_codes(df):
    cols = analysis_columns(df)
    assert "tv_min" in cols and not any(c.startswith("t0") or c.startswith("t1") for c in cols)
