# Automated dashboard refresh

BLS publishes one new year of ATUS microdata each summer. The `refresh` workflow
(`.github/workflows/refresh.yml`) picks it up with nobody touching the project:

```
every Monday ─► check bls.gov ─► new year? ─no─► stop
                                     │yes
                                     ▼
          download the latest 3 years ─► Spark analysis table ─► BLS benchmark check
                                     ▼
          weighted estimates + Fay–Herriot state model ─► 5 dashboard CSVs ─► tests
                                     ▼
          commit CSVs to GitHub ─► copy them to a Google Sheet ─► Tableau Public re-reads it daily
```

* **Rolling window.** The dashboard pools the latest three survey years
  (`tvest.releases.WINDOW`), which keeps state samples large enough for the small-area model.
  The headline tiles show which years are in use (`detail_label`, e.g. "2023–2025 · 22,363
  diaries"); filters use the stable label `Pooled`, so the workbook never needs editing.
* **Safe by default.** A 403 from bls.gov fails the run instead of being read as "no new data".
  Tests must pass before anything is committed or published. `dashboard/data/refresh.json`
  records which years and how many diaries the current extracts come from.
* **Commits are authored by the repository owner** (GitHub noreply address), not a bot.
* **Kept alive.** GitHub pauses scheduled workflows after 60 days without activity, so each
  scheduled run re-enables itself.

Tested end to end on 10 Dec 2026: bls.gov had 2024 and 2025, the rebuild produced 22,363
diaries for 2023–2025 and our 2024 estimate (2.600 h/day) matched BLS's published 2.60.

## What stays fixed

* **The raking bias chart** comes from a simulation of skewed panels. It shows how the
  method behaves, not a yearly statistic, so it is not rerun.
* **State covariates** (Census age structure, `data/external/state_covariates.csv`) are
  vintage 2023. Refresh them with `load_state_covariates(..., refresh=True)` when a newer
  Census vintage is wanted.
* **Notebooks and the README** document the original 2021–2023 analysis and are not rewritten.

## One-time setup (about 15 minutes, all in your own accounts)

### 1. GitHub secret for bls.gov
Repo → Settings → Secrets and variables → Actions → New repository secret:

| Secret | Value |
|---|---|
| `ATUS_CONTACT_EMAIL` | a contact email; bls.gov requires one in the User-Agent of scripted downloads |

With only this secret, the workflow already refreshes the CSVs in the repo.

### 2. Google Sheet + service account (for the live Tableau Public dashboard)
1. In [Google Cloud Console](https://console.cloud.google.com/), create a project, enable the
   **Google Sheets API**, then IAM → Service accounts → create one → Keys → Add key → JSON.
2. Create an empty Google Sheet. Share it with the service account's email
   (`…@….iam.gserviceaccount.com`) as **Editor**.
3. Add two more repository secrets:

| Secret | Value |
|---|---|
| `GOOGLE_SHEET_ID` | the long ID in the sheet's URL, between `/d/` and `/edit` |
| `GOOGLE_SERVICE_ACCOUNT_JSON` | the whole contents of the JSON key file |

4. Fill the sheet once: Actions → refresh → Run workflow (tick *force*). Each CSV becomes a
   tab: `kpis`, `tv_by_age_year`, `tv_by_day_age`, `tv_by_state`, `bias_before_after`.

Without these secrets the Sheets step is skipped, not failed.

### 3. Tableau Public, connected to the sheet
1. In Tableau Public: Connect → **Google Sheets** → sign in → pick the sheet.
2. Build the dashboard on those tabs (same fields and layout as `dashboard/README.md`).
3. File → Save to Tableau Public. In the publish dialog, tick
   **Keep this data in sync with Google Sheets**. Tableau Public then re-reads the sheet
   daily, so a refresh reaches the public dashboard within a day.

## Run it by hand

```bash
export ATUS_CONTACT_EMAIL=you@example.com
uv run python scripts/refresh.py check            # what's published vs what the dashboard has
uv run python scripts/refresh.py build --years 2023 2024 2025
uv sync --extra sheets && uv run python scripts/refresh.py sheets   # needs the Google secrets
```

`build` overwrites `data/processed/`, `reports/sae/state_estimates.csv` and `dashboard/data/`.
