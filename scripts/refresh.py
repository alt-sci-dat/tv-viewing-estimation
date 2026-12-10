"""Automated dashboard refresh: detect a new ATUS release, rebuild, publish the extracts.

Usage:
    uv run python scripts/refresh.py check [--force]   # is there a newer year on bls.gov?
    uv run python scripts/refresh.py build --years 2023 2024 2025
    uv run python scripts/refresh.py sheets             # mirror extracts to Google Sheets

``check`` compares the newest year published on bls.gov with the years recorded in
dashboard/data/refresh.json and, inside GitHub Actions, writes ``new`` and ``years``
to $GITHUB_OUTPUT for the next steps. ``build`` downloads the window's files, rebuilds
the analysis table in Spark, refits the state model and rewrites every extract.

Environment: ATUS_CONTACT_EMAIL (bls.gov access), GOOGLE_SHEET_ID and
GOOGLE_SERVICE_ACCOUNT_JSON (``sheets`` only).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

from tvest.estimate import load_analysis
from tvest.export import write_all
from tvest.releases import (
    FIRST_YEAR,
    WINDOW,
    RefreshState,
    latest_release,
    period_label,
    read_state,
    window,
    write_state,
)
from tvest.sae import state_estimates

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dashboard" / "data"
STATE = DATA / "refresh.json"
REPORTS = ROOT / "reports"


def github_output(**values: str) -> None:
    path = os.environ.get("GITHUB_OUTPUT")
    if path:
        with open(path, "a") as fh:
            for k, v in values.items():
                fh.write(f"{k}={v}\n")


def check(force: bool) -> int:
    state = read_state(STATE)
    current = state.years if state else []
    known = max(current) if current else FIRST_YEAR + WINDOW - 1
    target = window(latest_release(known))
    new = force or target != current
    print(f"dashboard covers {period_label(current) if current else 'nothing yet'}; "
          f"bls.gov has data through {max(target)} -> window {period_label(target)}; "
          f"rebuild: {new}")  # fmt: skip
    github_output(new=str(new).lower(), years=" ".join(map(str, target)))
    return 0


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), *args], check=True)


def build(years: list[int]) -> int:
    yrs = [str(y) for y in sorted(years)]
    run("download_atus.py", "--years", *yrs)
    run("build_analysis_table.py", "--years", *yrs)
    df = load_analysis(ROOT / "data" / "processed")
    if sorted(df.year.unique()) != sorted(years):
        raise SystemExit(f"analysis table holds {sorted(df.year.unique())}, expected {years}")
    covariates = pd.read_csv(ROOT / "data" / "external" / "state_covariates.csv")
    (REPORTS / "sae").mkdir(parents=True, exist_ok=True)
    state_estimates(df, covariates).to_csv(REPORTS / "sae" / "state_estimates.csv", index=False)
    written = write_all(df, REPORTS, DATA)
    write_state(STATE, RefreshState.now(years, len(df)))
    print(f"rebuilt {period_label(years)} from {len(df):,} diaries: {written}")
    return 0


def sheets() -> int:
    from tvest.sheets import push_extracts

    sheet_id = os.environ.get("GOOGLE_SHEET_ID")
    key = os.environ.get("GOOGLE_SERVICE_ACCOUNT_JSON")
    if not (sheet_id and key):
        print("GOOGLE_SHEET_ID / GOOGLE_SERVICE_ACCOUNT_JSON not set: skipping Google Sheets")
        return 0
    print(f"updated Google Sheet tabs: {push_extracts(DATA, sheet_id, key)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("check")
    p.add_argument("--force", action="store_true", help="rebuild even if no new year")
    p = sub.add_parser("build")
    p.add_argument("--years", nargs="+", type=int, required=True)
    sub.add_parser("sheets")
    args = parser.parse_args(argv)
    if args.cmd == "check":
        return check(args.force)
    if args.cmd == "build":
        return build(args.years)
    return sheets()


if __name__ == "__main__":
    sys.exit(main())
