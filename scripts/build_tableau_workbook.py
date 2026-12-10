"""Generate the Tableau workbook (dashboard/tv_viewing_dashboard.twb) from the CSV extracts.

Building the workbook in code keeps the dashboard reproducible: rerun this after
`make dashboard` and open the .twb in Tableau. The CSV paths are absolute, so
use File → Save As → Packaged Workbook (.twbx) to embed the data before sharing.

    uv run python scripts/build_tableau_workbook.py
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dashboard" / "data"
OUT = ROOT / "dashboard" / "tv_viewing_dashboard.twb"

BLUE, ORANGE, GREY = "#257de0", "#f47230", "#666666"
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SCENARIOS = ["Control (no skew)", "Older", "Older + higher-income", "Higher-income"]
ESTIMATORS = [
    "Unweighted", "Post-strat age×sex", "Rake age+sex+region", "Rake +income",
    "Rake +income, trimmed",
]  # fmt: skip
BIAS_ESTIMATORS = ["Unweighted", "Rake age+sex+region", "Rake +income"]
METHODS = ["Direct (survey-weighted)", "Model-based (Fay–Herriot, benchmarked)"]
PARAM = "[Parameters].[Parameter 1]"
HOURS_FMT = "n#,##0.00;-#,##0.00"

SOURCES = {
    "kpis": "Headline estimates",
    "tv_by_age_year": "TV by age and year",
    "tv_by_day_age": "TV by weekday and age",
    "tv_by_state": "TV by state",
    "bias_before_after": "Bias before and after weighting",
}


def q(s: str) -> str:
    return f'"{s}"'


def sub(parent: ET.Element, tag: str, text: str | None = None, **attrs) -> ET.Element:
    names = {k: k.replace("__", ":").replace("_", "-") if "__" in k else k for k in attrs}
    el = ET.SubElement(parent, tag, {names[k]: str(v) for k, v in attrs.items()})
    if text is not None:
        el.text = text
    return el


# ---------------------------------------------------------------------------
# Data sources
# ---------------------------------------------------------------------------


def column_types(name: str) -> dict[str, tuple[str, str]]:
    """{column: (datatype, role)} inferred from the CSV."""
    df = pd.read_csv(DATA / f"{name}.csv")
    out = {}
    for c, dt in df.dtypes.items():
        if pd.api.types.is_integer_dtype(dt):
            out[c] = ("integer", "measure")
        elif pd.api.types.is_float_dtype(dt):
            out[c] = ("real", "measure")
        else:  # strings and True/False flags stay strings
            out[c] = ("string", "dimension")
    return out


TYPES = {name: column_types(name) for name in SOURCES}
# Single survey years present in the extract, for the headline tile order.
YEARS = sorted(v for v in pd.read_csv(DATA / "kpis.csv", dtype=str).scope if v.isdigit())
CAPTIONS = {
    "estimate_hours": "TV hours/day", "hours": "TV hours/day", "age_grp": "Age group",
    "day_name": "Day", "scope": "Period", "bias": "Bias (min/day)", "scenario": "Panel skew",
    "estimator": "Weighting", "year": "Year", "state_name": "State", "cv": "CV",
    "ci_low_hours": "95% CI low", "ci_high_hours": "95% CI high", "n": "Respondents",
    "gamma": "Weight on direct estimate", "weighted": "Weighted", "rmse": "RMSE (min/day)",
    "deff": "Design effect", "bias_removed_pct": "Bias removed (%)",
}  # fmt: skip
CALCS: dict[str, dict[str, tuple[str, str]]] = {}  # calculated fields per source


def column_attrs(name: str, c: str) -> dict:
    if c in CALCS.get(name, {}):
        return {"caption": CALCS[name][c][0], "datatype": "string", "name": f"[{c}]",
                "role": "dimension", "type": "nominal"}  # fmt: skip
    dt, role = TYPES[name][c]
    attrs = {"datatype": dt, "name": f"[{c}]", "role": role,
             "type": "quantitative" if role == "measure" else "nominal"}  # fmt: skip
    if c in CAPTIONS:
        attrs["caption"] = CAPTIONS[c]
    if c.endswith("hours"):
        attrs["default-format"] = HOURS_FMT
    if c == "state_name":
        attrs["semantic-role"] = "[State].[Name]"
    return attrs


def add_column(parent: ET.Element, name: str, c: str) -> None:
    el = sub(parent, "column", **column_attrs(name, c))
    if c in CALCS.get(name, {}):
        sub(el, "calculation", **{"class": "tableau"}, formula=CALCS[name][c][1])


def ds_name(name: str) -> str:
    return f"federated.{name}"


def field(name: str, col: str, agg: str | None = None) -> str:
    """Qualified column-instance reference, e.g. [federated.kpis].[avg:estimate_hours:qk]."""
    if agg is None:
        return f"[{ds_name(name)}].[none:{col}:nk]"
    return f"[{ds_name(name)}].[{agg}:{col}:qk]"


def add_parameters(datasources: ET.Element) -> None:
    ds = sub(datasources, "datasource", hasconnection="false", inline="true",
             name="Parameters", version="18.1")  # fmt: skip
    sub(ds, "aliases", enabled="yes")
    col = sub(ds, "column", caption="Estimate type", datatype="string", name="[Parameter 1]",
              **{"param-domain-type": "list"}, role="measure", type="nominal",
              value=q(METHODS[0]))  # fmt: skip
    sub(col, "calculation", **{"class": "tableau"}, formula=q(METHODS[0]))
    members = sub(col, "members")
    for m in METHODS:
        sub(members, "member", value=q(m))


def param_dependency(parent: ET.Element) -> None:
    dep = sub(parent, "datasource-dependencies", datasource="Parameters")
    col = sub(dep, "column", caption="Estimate type", datatype="string", name="[Parameter 1]",
              **{"param-domain-type": "list"}, role="measure", type="nominal",
              value=q(METHODS[0]))  # fmt: skip
    sub(col, "calculation", **{"class": "tableau"}, formula=q(METHODS[0]))
    members = sub(col, "members")
    for m in METHODS:
        sub(members, "member", value=q(m))


def add_datasource(datasources: ET.Element, name: str) -> None:
    ds = sub(datasources, "datasource", caption=SOURCES[name], inline="true",
             name=ds_name(name), version="18.1")  # fmt: skip
    conn = sub(ds, "connection", **{"class": "federated"})
    named = sub(sub(conn, "named-connections"), "named-connection",
                caption=name, name=f"textscan.{name}")  # fmt: skip
    sub(named, "connection", **{"class": "textscan"}, directory=str(DATA),
        filename=f"{name}.csv", password="", server="")  # fmt: skip
    rel = sub(conn, "relation", connection=f"textscan.{name}", name=f"{name}.csv",
              table=f"[{name}#csv]", type="table")  # fmt: skip
    cols = sub(rel, "columns", **{"character-set": "UTF-8"}, header="yes",
               locale="en_US", separator=",")  # fmt: skip
    for i, (c, (dt, _)) in enumerate(TYPES[name].items()):
        sub(cols, "column", datatype=dt, name=c, ordinal=i)
    sub(ds, "aliases", enabled="yes")
    for c in [*TYPES[name], *CALCS.get(name, {})]:
        add_column(ds, name, c)
    if name == "bias_before_after":  # colour map lives on the data source, as Tableau stores it
        sub(ds, "column-instance", column="[weighted]", derivation="None",
            name="[none:weighted:nk]", pivot="key", type="nominal")  # fmt: skip
        rule = sub(sub(ds, "style"), "style-rule", element="mark")
        enc = sub(rule, "encoding", attr="color", field="[none:weighted:nk]", type="palette")
        for bucket, colour in {"False": GREY, "True": BLUE}.items():
            sub(sub(enc, "map", to=colour), "bucket", q(bucket))
    if name == "tv_by_state":
        calc = sub(ds, "column", caption="Method selected", datatype="boolean",
                   name="[Calculation_method]", role="dimension", type="nominal")  # fmt: skip
        sub(calc, "calculation", **{"class": "tableau"}, formula=f"[method] = {PARAM}")
        sub(sub(ds, "semantic-values"), "semantic-value", key="[Country].[Name]",
            value=q("United States"))  # fmt: skip
        param_dependency(ds)


# ---------------------------------------------------------------------------
# Worksheets
# ---------------------------------------------------------------------------


class Sheet:
    """Collects the column instances a worksheet uses so its dependencies can be declared."""

    def __init__(self, name: str, source: str):
        self.name, self.source = name, source
        self.dims: set[str] = set()
        self.measures: set[tuple[str, str]] = set()
        self.extra_columns: list[dict] = []
        self.uses_param = False
        self.is_map = False

    def d(self, col: str) -> str:
        self.dims.add(col)
        return field(self.source, col)

    def m(self, col: str, agg: str = "avg") -> str:
        self.measures.add((col, agg))
        return field(self.source, col, agg)

    def dependencies(self, view: ET.Element) -> None:
        dss = sub(view, "datasources")
        sub(dss, "datasource", caption=SOURCES[self.source], name=ds_name(self.source))
        if self.uses_param:
            sub(dss, "datasource", name="Parameters")
        if self.is_map:
            sub(sub(view, "mapsources"), "mapsource", name="Tableau")
        if self.uses_param:
            param_dependency(view)
        dep = sub(view, "datasource-dependencies", datasource=ds_name(self.source))
        cols = sorted((self.dims | {c for c, _ in self.measures}) - {"Calculation_method"})
        for c in cols:
            add_column(dep, self.source, c)
        for extra in self.extra_columns:
            el = sub(dep, "column", **{k: v for k, v in extra.items() if k != "formula"})
            if "formula" in extra:
                sub(el, "calculation", **{"class": "tableau"}, formula=extra["formula"])
        for c in sorted(self.dims):
            sub(dep, "column-instance", column=f"[{c}]", derivation="None",
                name=f"[none:{c}:nk]", pivot="key", type="nominal")  # fmt: skip
        for c, agg in sorted(self.measures):
            sub(dep, "column-instance", column=f"[{c}]", derivation=agg.capitalize(),
                name=f"[{agg}:{c}:qk]", pivot="key", type="quantitative")  # fmt: skip


def manual_sort(view: ET.Element, ref: str, order: list[str]) -> None:
    ms = sub(view, "manual-sort", column=ref, direction="ASC")
    dic = sub(ms, "dictionary")
    for v in order:
        sub(dic, "bucket", q(v))


def member_filter(view: ET.Element, ref: str, keep: list[str] | None = None,
                  drop: list[str] | None = None, quote: bool = True) -> None:  # fmt: skip
    level = ref.split("].[", 1)[1].rstrip("]")
    f = sub(view, "filter", **{"class": "categorical"}, column=ref)
    val = q if quote else str
    if keep is not None:
        if len(keep) == 1:
            sub(f, "groupfilter", function="member", level=f"[{level}]", member=val(keep[0]),
                user__ui_domain="database", user__ui_enumeration="inclusive",
                user__ui_marker="enumerate")  # fmt: skip
        else:
            u = sub(f, "groupfilter", function="union", user__ui_domain="database",
                    user__ui_enumeration="inclusive", user__ui_marker="enumerate")  # fmt: skip
            for k in keep:
                sub(u, "groupfilter", function="member", level=f"[{level}]", member=val(k))
    else:
        ex = sub(f, "groupfilter", function="except", user__ui_domain="database",
                 user__ui_enumeration="exclusive", user__ui_marker="enumerate")  # fmt: skip
        sub(ex, "groupfilter", function="level-members", level=f"[{level}]")
        for d in drop:
            sub(ex, "groupfilter", function="member", level=f"[{level}]", member=val(d))


def worksheet(
    worksheets: ET.Element,
    sheet: Sheet,
    *,
    rows: str,
    cols: str,
    mark: str,
    encodings: list[tuple[str, str]] = (),
    filters=(),
    sorts=(),
    label: list[tuple[str, dict]] | None = None,
    mark_color: str | None = None,
    palette: tuple[str, dict[str, str]] | None = None,
    title: str | None = None,
    show_labels: bool = False,
) -> None:
    ws = sub(worksheets, "worksheet", name=sheet.name)
    if title:
        lay = sub(ws, "layout-options")
        t = sub(sub(lay, "title"), "formatted-text")
        sub(t, "run", title, bold="true", fontsize="12", fontcolor="#191919")
    table = sub(ws, "table")
    view = sub(table, "view")
    sheet.dependencies(view)
    for fn in filters:
        fn(view)
    for fn in sorts:
        fn(view)
    if any(f for f in filters):
        slices = sub(view, "slices")
        for el in view.findall("filter"):
            sub(slices, "column", el.get("column"))
    sub(view, "aggregation", value="true")
    style = sub(table, "style")
    if palette:
        ref, mapping = palette
        rule = sub(style, "style-rule", element="mark")
        enc = sub(rule, "encoding", attr="color", field=ref, type="palette")
        for bucket, colour in mapping.items():
            sub(sub(enc, "map", to=colour), "bucket", q(bucket))
    panes = sub(table, "panes")
    pane = sub(panes, "pane", **{"selection-relaxation-option": "selection-relaxation-allow"})
    sub(sub(pane, "view"), "breakdown", value="auto")
    sub(pane, "mark", **{"class": mark})
    if encodings:
        enc = sub(pane, "encodings")
        for kind, ref in encodings:
            sub(enc, kind, column=ref)
    if label:
        ft = sub(sub(pane, "customized-label"), "formatted-text")
        for text, attrs in label:
            sub(ft, "run", text, **attrs)
    if mark_color or show_labels:
        rule = sub(sub(pane, "style"), "style-rule", element="mark")
        if mark_color:
            sub(rule, "format", attr="mark-color", value=mark_color)
        if show_labels:
            sub(rule, "format", attr="mark-labels-show", value="true")
    sub(table, "rows", rows) if rows else sub(table, "rows")
    sub(table, "cols", cols) if cols else sub(table, "cols")


def build_worksheets(worksheets: ET.Element) -> None:
    # 1. KPI tiles
    s = Sheet("Headline", "kpis")
    scope = s.d("scope")
    worksheet(
        worksheets, s, rows="", cols=scope, mark="Text",
        encodings=[("text", s.d("estimate_label")), ("text", s.d("ci_label")),
                   ("text", s.d("detail_label"))],
        # "Pooled" first; single years follow in ascending order whatever years the data holds.
        sorts=[lambda v: manual_sort(v, scope, ["Pooled", *YEARS])],
        title="Average daily TV time, US population 15+",
    )  # fmt: skip

    # 2. TV by age, with a year filter
    s = Sheet("TV by age", "tv_by_age_year")
    age, year = s.d("age_grp"), s.d("year")
    est = s.m("estimate_hours")
    tooltip = [("tooltip", s.m("ci_low_hours")), ("tooltip", s.m("ci_high_hours")),
               ("tooltip", s.m("n", "sum"))]  # fmt: skip
    worksheet(
        worksheets, s, rows=est, cols=age, mark="Bar", encodings=tooltip,
        filters=[lambda v: member_filter(v, year, keep=["Pooled"])],
        mark_color=BLUE, show_labels=True, title="TV hours per day by age group",
    )  # fmt: skip

    # 3. Weekday × age heatmap
    s = Sheet("Weekday x age", "tv_by_day_age")
    day, age = s.d("day_name"), s.d("age_grp")
    est = s.m("estimate_hours")
    worksheet(
        worksheets, s, rows=age, cols=day, mark="Square",
        encodings=[("color", est), ("text", est), ("tooltip", s.m("ci_low_hours")),
                   ("tooltip", s.m("ci_high_hours"))],
        filters=[lambda v: member_filter(v, age, drop=["All ages"])],
        sorts=[lambda v: manual_sort(v, day, DAYS)], show_labels=True,
        title="TV hours per day by weekday and age",
    )  # fmt: skip

    # 4. State map with the Direct / Model-based switch
    s = Sheet("State map", "tv_by_state")
    s.uses_param = True
    st = s.d("state_name")
    hours = s.m("hours")
    s.extra_columns = [
        {"caption": "Method selected", "datatype": "boolean", "name": "[Calculation_method]",
         "role": "dimension", "type": "nominal", "formula": f"[method] = {PARAM}"},
        {"datatype": "string", "name": "[method]", "role": "dimension", "type": "nominal"},
    ]  # fmt: skip
    s.is_map = True
    method_ref = f"[{ds_name('tv_by_state')}].[none:Calculation_method:nk]"
    s.dims.add("Calculation_method")

    def method_filter(v):
        member_filter(v, method_ref, keep=["true"], quote=False)

    tooltips = [("tooltip", s.m(c)) for c in ("ci_low_hours", "ci_high_hours", "cv")]
    tooltips += [("tooltip", s.m("n", "sum")),
                 ("tooltip", s.m("gamma"))]  # fmt: skip
    ds = ds_name("tv_by_state")
    worksheet(
        worksheets, s, rows=f"[{ds}].[Latitude (generated)]",
        cols=f"[{ds}].[Longitude (generated)]", mark="Multipolygon",
        encodings=[("color", hours), ("lod", st), *tooltips,
                   ("geometry", f"[{ds}].[Geometry (generated)]")],
        filters=[method_filter], title="TV hours per day by state",
    )  # fmt: skip

    # 5. Bias before and after weighting
    s = Sheet("Bias before and after", "bias_before_after")
    scen, est_, w = s.d("scenario"), s.d("estimator"), s.d("weighted")
    bias = s.m("bias", "sum")
    tooltip = [("tooltip", s.m("rmse", "sum")), ("tooltip", s.m("deff", "sum")),
               ("tooltip", s.m("bias_removed_pct", "sum"))]  # fmt: skip
    worksheet(
        worksheets, s, rows=f"({scen} / {est_})", cols=bias, mark="Bar",
        encodings=[("color", w), *tooltip],
        filters=[lambda v: member_filter(v, scen, drop=["Control (no skew)"]),
                 lambda v: member_filter(v, est_, keep=BIAS_ESTIMATORS)],
        sorts=[lambda v: manual_sort(v, scen, SCENARIOS),
               lambda v: manual_sort(v, est_, ESTIMATORS)],
        show_labels=True,
        title="Bias of a skewed panel (min/day) before and after weighting",
    )  # fmt: skip


# ---------------------------------------------------------------------------
# Dashboard and windows
# ---------------------------------------------------------------------------

LAYOUT = [  # (zone, x, y, w, h) in 1/100,000 of the dashboard
    ("title", 0, 0, 100000, 7000),
    ("Headline", 0, 7000, 100000, 17000),
    ("TV by age", 0, 24000, 50000, 38000),
    ("param", 50000, 24000, 50000, 5000),
    ("State map", 50000, 29000, 50000, 33000),
    ("Weekday x age", 0, 62000, 50000, 34000),
    ("Bias before and after", 50000, 62000, 50000, 34000),
    ("footer", 0, 96000, 100000, 4000),
]
SHEETS = ["Headline", "TV by age", "State map", "Weekday x age", "Bias before and after"]


def build_dashboard(root: ET.Element) -> None:
    db = sub(sub(root, "dashboards"), "dashboard", name="TV Viewing Dashboard")
    sub(db, "style")
    sub(db, "size", maxheight=900, maxwidth=1200, minheight=900, minwidth=1200)
    sub(sub(db, "datasources"), "datasource", name="Parameters")
    param_dependency(db)
    zones = sub(db, "zones")
    top = sub(zones, "zone", h=100000, id=1, **{"type-v2": "layout-basic"}, w=100000, x=0, y=0)
    for i, (name, x, y, w, h) in enumerate(LAYOUT, start=2):
        geo = {"h": h, "id": i, "w": w, "x": x, "y": y}
        if name == "title":
            z = sub(top, "zone", **geo, **{"type-v2": "text"})
            ft = sub(z, "formatted-text")
            sub(ft, "run", "How much TV does America watch?", bold="true", fontsize="20",
                fontcolor="#191919")  # fmt: skip
            sub(ft, "run", "Æ\n")
            sub(ft, "run", "Survey-weighted estimates from the American Time Use Survey, "
                "pooled over the latest three survey years (see the headline tiles), with 95% "
                "confidence intervals from 160 replicate weights. Refreshed automatically when "
                "BLS publishes a new year.", fontsize="10", fontcolor=GREY)  # fmt: skip
        elif name == "footer":
            z = sub(top, "zone", **geo, **{"type-v2": "text"})
            sub(sub(z, "formatted-text"), "run",
                "Source: BLS American Time Use Survey microdata; Census Bureau population "
                "estimates. State model: Fay–Herriot EBLUP benchmarked to the national "
                "estimate.", fontsize="8", fontcolor=GREY)  # fmt: skip
        elif name == "param":
            sub(top, "zone", **geo, mode="compact", param=PARAM, **{"type-v2": "paramctrl"})
        else:
            sub(top, "zone", **geo, name=name)


RIGHT_CARDS = {  # (type, param) cards shown to the right of each worksheet
    "TV by age": [("filter", field("tv_by_age_year", "year"))],
    "State map": [("parameter", PARAM), ("color", field("tv_by_state", "hours", "avg"))],
    "Weekday x age": [("color", field("tv_by_day_age", "estimate_hours", "avg"))],
    "Bias before and after": [("color", field("bias_before_after", "weighted"))],
}


def build_windows(root: ET.Element) -> None:
    windows = sub(root, "windows", **{"source-height": "37"})
    for name in SHEETS:
        cards = sub(sub(windows, "window", **{"class": "worksheet"}, name=name), "cards")
        left = sub(sub(cards, "edge", name="left"), "strip", size="160")
        for kind in ("pages", "filters", "marks"):
            sub(left, "card", type=kind)
        top = sub(cards, "edge", name="top")
        for kind, size in (("columns", "2147483647"), ("rows", "2147483647"), ("title", "31")):
            sub(sub(top, "strip", size=size), "card", type=kind)
        if name in RIGHT_CARDS:
            right = sub(sub(cards, "edge", name="right"), "strip", size="160")
            for kind, param in RIGHT_CARDS[name]:
                attrs = {"param": param, "type": kind}
                if kind == "color":
                    attrs["pane-specification-id"] = "0"
                sub(right, "card", **attrs)
    win = sub(windows, "window", **{"class": "dashboard"}, maximized="true",
              name="TV Viewing Dashboard")  # fmt: skip
    vps = sub(win, "viewpoints")
    for name in SHEETS:
        sub(sub(vps, "viewpoint", name=name), "zoom", type="entire-view")
    sub(win, "active", id="-1")
    sub(sub(win, "device-preview"), "device", **{"is-portrait": "true"}, name="Generic Phone",
        type="Phone")  # fmt: skip


def build() -> ET.ElementTree:
    root = ET.Element("workbook", {
        "locale": "en_US", "source-build": "2026.3.0 (20263.26.1120.1648)",
        "source-platform": "mac", "version": "18.1",
        "xmlns:user": "http://www.tableausoftware.com/xml/user",
    })  # fmt: skip
    # SortTagCleanup enables <manual-sort> inside worksheet views.
    sub(sub(root, "document-format-change-manifest"), "SortTagCleanup")
    datasources = sub(root, "datasources")
    add_parameters(datasources)
    for name in SOURCES:
        add_datasource(datasources, name)
    build_worksheets(sub(root, "worksheets"))
    build_dashboard(root)
    build_windows(root)
    ET.indent(root)
    return ET.ElementTree(root)


def main() -> None:
    tree = build()
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    OUT.write_text("<?xml version='1.0' encoding='utf-8' ?>\n" + xml + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
