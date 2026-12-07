"""Derived analysis variables for the integrated ATUS respondent table (Spark)."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import chain

from pyspark.sql import Column, DataFrame
from pyspark.sql import functions as F

from tvest.ingest import ACTIVITY_COL

TV_CODES = ("t120303", "t120304")  # TV & movies (not religious) + TV (religious)

# Activity groups by ATUS lexicon tier-1 (and tier-2 for sleep) prefixes.
# TV is removed from leisure so activity features never leak the target.
ACTIVITY_GROUPS: dict[str, tuple[str, ...]] = {
    "sleep_min": ("t0101",),
    "personal_care_min": ("t01",),
    "household_min": ("t02",),
    "caring_min": ("t03", "t04"),
    "work_min": ("t05",),
    "education_min": ("t06",),
    "shopping_services_min": ("t07", "t08", "t09", "t10"),
    "eating_min": ("t11",),
    "leisure_non_tv_min": ("t12",),
    "sports_min": ("t13",),
    "religious_volunteer_min": ("t14", "t15"),
    "phone_min": ("t16",),
    "travel_min": ("t18",),
}

AGE_BINS = ((15, 24), (25, 34), (35, 44), (45, 54), (55, 64), (65, 74), (75, 85))
DAY_NAMES = {1: "Sun", 2: "Mon", 3: "Tue", 4: "Wed", 5: "Thu", 6: "Fri", 7: "Sat"}
REGIONS = {1: "Northeast", 2: "Midwest", 3: "South", 4: "West"}
LABOR_FORCE = {
    1: "Employed",
    2: "Employed",
    3: "Unemployed",
    4: "Unemployed",
    5: "Not in labor force",
}
# HEFAMINC 16 brackets → 6 bands.
INCOME_BANDS = (
    (1, 7, "<$25k"),
    (8, 11, "$25-50k"),
    (12, 13, "$50-75k"),
    (14, 14, "$75-100k"),
    (15, 15, "$100-150k"),
    (16, 16, "$150k+"),
)
# PEEDUCA 31..46 → 5 bands.
EDUC_BANDS = (
    (31, 38, "Less than HS"),
    (39, 39, "HS graduate"),
    (40, 42, "Some college/Assoc"),
    (43, 43, "Bachelor's"),
    (44, 46, "Advanced degree"),
)
STATE_ABBR = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT", 10: "DE", 11: "DC",
    12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL", 18: "IN", 19: "IA", 20: "KS",
    21: "KY", 22: "LA", 23: "ME", 24: "MD", 25: "MA", 26: "MI", 27: "MN", 28: "MS",
    29: "MO", 30: "MT", 31: "NE", 32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY",
    37: "NC", 38: "ND", 39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC",
    46: "SD", 47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV",
    55: "WI", 56: "WY",
}  # fmt: skip


def _map(col: str, mapping: Mapping[int, str]) -> Column:
    lookup = F.create_map(*chain.from_iterable((F.lit(k), F.lit(v)) for k, v in mapping.items()))
    return lookup[F.col(col)]


def _bands(col: str, bands: tuple[tuple[int, int, str], ...]) -> Column:
    expr = None
    for lo, hi, label in bands:
        cond = F.col(col).between(lo, hi)
        expr = F.when(cond, label) if expr is None else expr.when(cond, label)
    return expr.otherwise(None)


def _sum_cols(cols: list[str]) -> Column:
    return sum((F.col(c) for c in cols), F.lit(0)) if cols else F.lit(0)


def activity_groups(df: DataFrame) -> dict[str, Column]:
    acts = [c for c in df.columns if ACTIVITY_COL.match(c)]
    out = {}
    for name, prefixes in ACTIVITY_GROUPS.items():
        cols = [c for c in acts if c.startswith(prefixes)]
        if name == "leisure_non_tv_min":
            cols = [c for c in cols if c not in TV_CODES]
        out[name] = _sum_cols(cols)
    out["total_min"] = _sum_cols(acts)
    return out


def age_group() -> Column:
    expr = None
    for lo, hi in AGE_BINS:
        label = f"{lo}-{hi}" if hi < 85 else f"{lo}+"
        cond = F.col("TEAGE").between(lo, hi)
        expr = F.when(cond, label) if expr is None else expr.when(cond, label)
    return expr


def race_ethnicity() -> Column:
    return (
        F.when(F.col("PEHSPNON") == 1, "Hispanic")
        .when(F.col("PTDTRACE") == 1, "White NH")
        .when(F.col("PTDTRACE") == 2, "Black NH")
        .when(F.col("PTDTRACE") == 4, "Asian NH")
        .when(F.col("PTDTRACE").isNotNull(), "Other NH")
    )


def add_features(df: DataFrame) -> DataFrame:
    """Add target, calendar, demographic and activity-group columns."""
    out = df.withColumns(
        {
            "tv_min": _sum_cols([c for c in TV_CODES if c in df.columns]),
            "year": F.substring(F.col("TUCASEID").cast("string"), 1, 4).cast("int"),
            "day_name": _map("TUDIARYDAY", DAY_NAMES),
            "weekend": (F.col("TUDIARYDAY").isin(1, 7) | (F.col("TRHOLIDAY") == 1)),
            "age_grp": age_group(),
            "sex": F.when(F.col("TESEX") == 1, "Male").when(F.col("TESEX") == 2, "Female"),
            "region": _map("GEREG", REGIONS),
            "state": _map("GESTFIPS", STATE_ABBR),
            "labor_force": _map("TELFS", LABOR_FORCE),
            "employed": F.col("TELFS").isin(1, 2),
            "income_band": _bands("HEFAMINC", INCOME_BANDS),
            "educ_band": _bands("PEEDUCA", EDUC_BANDS),
            "race_eth": race_ethnicity(),
            "metro": F.when(F.col("GTMETSTA") == 1, "Metro").when(
                F.col("GTMETSTA") == 2, "Non-metro"
            ),
            "has_children": F.col("TRCHILDNUM") > 0,
        }
    )
    return out.withColumns(activity_groups(df))


def analysis_columns(df: DataFrame) -> list[str]:
    """Analysis-table columns: everything except the ~400 raw activity codes."""
    return [c for c in df.columns if not ACTIVITY_COL.match(c)]
