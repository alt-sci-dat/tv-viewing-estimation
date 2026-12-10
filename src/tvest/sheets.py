"""Mirror the dashboard extracts to a Google Sheet that Tableau Public keeps in sync.

Tableau Public cannot refresh a packaged workbook's CSVs, but it can re-read a Google
Sheet every day ("Keep this data in sync"). So each refresh writes every extract to its
own tab of one spreadsheet, and the published dashboard picks the new numbers up itself.

Credentials come from a Google Cloud *service account* (a robot account): its JSON key
is passed in, never stored in the repo, and the spreadsheet is shared with the service
account's email as an editor. Needs the optional dependency: ``uv sync --extra sheets``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

SCOPES = ["https://www.googleapis.com/auth/spreadsheets"]


def table_values(df: pd.DataFrame) -> list[list]:
    """Header row + rows as plain JSON-safe values (no NaN, numpy types or bools as text)."""
    clean = df.astype(object).where(df.notna(), "")
    rows = [[v.item() if hasattr(v, "item") else v for v in row] for row in clean.to_numpy()]
    return [list(df.columns), *rows]


def push_tables(spreadsheet, tables: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Replace each tab's contents (tab name = table name), creating missing tabs.

    ``spreadsheet`` is a gspread Spreadsheet (or anything with the same three methods).
    """
    existing = {ws.title: ws for ws in spreadsheet.worksheets()}
    written = {}
    for name, df in tables.items():
        values = table_values(df)
        ws = existing.get(name) or spreadsheet.add_worksheet(
            title=name, rows=len(values), cols=len(values[0])
        )
        ws.clear()
        ws.update(values, range_name="A1")
        written[name] = len(df)
    return written


def open_spreadsheet(spreadsheet_id: str, service_account_json: str):
    import gspread  # optional dependency

    info = json.loads(service_account_json)
    return gspread.service_account_from_dict(info, scopes=SCOPES).open_by_key(spreadsheet_id)


def push_extracts(data_dir: Path, spreadsheet_id: str, service_account_json: str) -> dict:
    tables = {p.stem: pd.read_csv(p) for p in sorted(Path(data_dir).glob("*.csv"))}
    return push_tables(open_spreadsheet(spreadsheet_id, service_account_json), tables)
