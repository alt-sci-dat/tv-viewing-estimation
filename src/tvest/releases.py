"""Detect new ATUS releases on bls.gov and decide which survey years the dashboard covers.

BLS publishes one new ATUS year each summer. The automated refresh asks bls.gov which
years exist, keeps a rolling window of the latest ``WINDOW`` years (three pooled years
keep state samples large enough for the small-area model), and rebuilds only when that
window differs from the one recorded in ``dashboard/data/refresh.json``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

BASE_URL = "https://www.bls.gov/tus/datafiles/{name}-{year}.zip"
FIRST_YEAR = 2021  # first year of the single-year file layout (TUFINLWGT) this project reads
WINDOW = 3


def user_agent() -> dict[str, str]:
    """bls.gov answers scripted requests with 403 unless the User-Agent carries a contact."""
    email = os.environ.get("ATUS_CONTACT_EMAIL")
    if not email:
        raise SystemExit(
            "bls.gov needs a contact email in the User-Agent for scripted access: "
            "set ATUS_CONTACT_EMAIL (a repository secret in GitHub Actions)."
        )
    return {"User-Agent": f"tvest-atus-downloader/0.1 ({email})"}


def zip_url(year: int, name: str = "atussum") -> str:
    return BASE_URL.format(name=name, year=year)


def is_released(year: int, get: Callable[..., requests.Response] | None = None) -> bool:
    """True if every file the pipeline needs is published for ``year``.

    A 404 (or an HTML page instead of a zip) means "not released yet". Any other error,
    such as a 403 from bot protection, is raised: silently treating it as "no new data"
    would hide a broken refresh.
    """
    get = get or requests.get
    for name in ("atussum", "atusresp", "atuscps", "atuswgts"):
        resp = get(zip_url(year, name), headers=user_agent(), timeout=60, stream=True)
        try:
            if resp.status_code == 404:
                return False
            resp.raise_for_status()
            head = next(resp.iter_content(4), b"")
        finally:
            resp.close()
        if not head.startswith(b"PK"):
            return False
    return True


def latest_release(
    known: int, check: Callable[[int], bool] = is_released, look_ahead: int = 3
) -> int:
    """Newest released year, probing forward from ``known`` (a year already confirmed).

    Stops at the first missing year: ATUS years are released in order.
    """
    latest = known
    for year in range(known + 1, known + 1 + look_ahead):
        if not check(year):
            break
        latest = year
    return latest


def window(latest: int, size: int = WINDOW) -> list[int]:
    return list(range(max(FIRST_YEAR, latest - size + 1), latest + 1))


def period_label(years: list[int]) -> str:
    lo, hi = min(years), max(years)
    return str(lo) if lo == hi else f"{lo}–{hi}"


@dataclass
class RefreshState:
    """What the committed dashboard extracts were built from."""

    years: list[int]
    period: str
    respondents: int
    refreshed_at: str

    @classmethod
    def now(cls, years: list[int], respondents: int) -> RefreshState:
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        return cls(sorted(years), period_label(years), int(respondents), stamp)


def read_state(path: Path) -> RefreshState | None:
    if not path.exists():
        return None
    return RefreshState(**json.loads(path.read_text()))


def write_state(path: Path, state: RefreshState) -> None:
    path.write_text(json.dumps(asdict(state), indent=2, ensure_ascii=False) + "\n")
