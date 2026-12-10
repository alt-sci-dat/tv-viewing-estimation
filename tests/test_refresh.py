"""Automated refresh: release detection, the year window, refresh state and Sheets export."""

import numpy as np
import pandas as pd
import pytest

from tvest.releases import (
    RefreshState,
    is_released,
    latest_release,
    period_label,
    read_state,
    window,
    write_state,
)
from tvest.sheets import push_tables, table_values


class FakeResponse:
    def __init__(self, status: int, body: bytes = b""):
        self.status_code, self.body = status, body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def iter_content(self, n):
        yield self.body[:n]

    def close(self):
        pass


@pytest.fixture(autouse=True)
def contact(monkeypatch):
    monkeypatch.setenv("ATUS_CONTACT_EMAIL", "test@example.com")


def test_is_released_needs_every_file_as_a_zip():
    assert is_released(2024, get=lambda url, **kw: FakeResponse(200, b"PK\x03\x04"))
    assert not is_released(2026, get=lambda url, **kw: FakeResponse(404))
    # An HTML "page not found" served with 200 is not a release.
    assert not is_released(2026, get=lambda url, **kw: FakeResponse(200, b"<!DOCTYPE"))


def test_is_released_raises_when_blocked():
    with pytest.raises(RuntimeError, match="403"):
        is_released(2024, get=lambda url, **kw: FakeResponse(403))


def test_is_released_sends_contact_user_agent():
    seen = []

    def get(url, headers, **kw):
        seen.append((url, headers["User-Agent"]))
        return FakeResponse(200, b"PK")

    is_released(2024, get=get)
    assert {u.rsplit("/", 1)[1] for u, _ in seen} == {
        "atussum-2024.zip", "atusresp-2024.zip", "atuscps-2024.zip", "atuswgts-2024.zip"
    }  # fmt: skip
    assert all("test@example.com" in ua for _, ua in seen)


def test_latest_release_stops_at_first_gap():
    published = {2024, 2025, 2027}
    assert latest_release(2023, check=lambda y: y in published) == 2025
    assert latest_release(2023, check=lambda y: False) == 2023


def test_window_and_labels():
    assert window(2025) == [2023, 2024, 2025]
    assert window(2021) == [2021]  # never reaches back before the single-year layout
    assert period_label([2023, 2024, 2025]) == "2023–2025"
    assert period_label([2024]) == "2024"


def test_state_round_trip(tmp_path):
    path = tmp_path / "refresh.json"
    assert read_state(path) is None
    write_state(path, RefreshState.now([2025, 2023, 2024], 25000))
    state = read_state(path)
    assert state.years == [2023, 2024, 2025] and state.period == "2023–2025"
    assert "–" in path.read_text()  # stored as readable UTF-8


class FakeSheet:
    def __init__(self, title):
        self.title, self.values, self.cleared = title, None, False

    def clear(self):
        self.cleared = True

    def update(self, values, range_name):
        self.values = values


class FakeSpreadsheet:
    def __init__(self, titles):
        self.tabs = {t: FakeSheet(t) for t in titles}

    def worksheets(self):
        return list(self.tabs.values())

    def add_worksheet(self, title, rows, cols):
        self.tabs[title] = FakeSheet(title)
        return self.tabs[title]


def test_table_values_are_json_safe():
    df = pd.DataFrame({"a": [1, 2], "b": [np.nan, 0.5], "c": [True, False]})
    values = table_values(df)
    assert values[0] == ["a", "b", "c"]
    assert values[1] == [1, "", True] and type(values[1][0]) is int


def test_push_tables_reuses_and_creates_tabs():
    book = FakeSpreadsheet(["kpis"])
    written = push_tables(book, {"kpis": pd.DataFrame({"x": [1]}),
                                 "tv_by_state": pd.DataFrame({"y": [1, 2]})})  # fmt: skip
    assert written == {"kpis": 1, "tv_by_state": 2}
    assert book.tabs["kpis"].cleared and book.tabs["kpis"].values == [["x"], [1]]
    assert book.tabs["tv_by_state"].values[0] == ["y"]
