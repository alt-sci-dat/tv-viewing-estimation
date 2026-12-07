# Project Plan

The plan has 9 phases (0–8) and assumes about 2–3 weeks of evenings. Each phase ends with a notebook, a module under `src/tvest/`, and tests.

```
tv-viewing-estimation/
├── data/raw/            # downloaded zips (gitignored)
├── data/processed/      # parquet analysis table (gitignored)
├── src/tvest/
│   ├── spark.py         # SparkSession factory
│   ├── ingest.py        # schemas, load, clean codes, join      (R1)
│   ├── features.py      # derived vars                          (R1.5)
│   ├── estimate.py      # weighted mean, replicate SE           (R2)
│   ├── weighting.py     # skewed sampler, IPF raking, deff      (R3)
│   ├── impute.py        # masking + imputers + metrics          (R4)
│   ├── fusion.py        # PCA + KNN matching + baselines        (R5)
│   ├── sae.py           # direct + Fay–Herriot REML             (R6)
│   └── export.py        # Tableau CSVs                          (R7)
├── scripts/download_atus.py
├── notebooks/01_ingest … 07_dashboard_export
├── tests/
├── dashboard/           # CSV extracts + screenshot
└── docs/ (research, REQUIREMENTS, PLAN)
```

| Phase | When | Work | Done when |
|---|---|---|---|
| **0. Research** ✅ | done | Data and methods research, requirements, plan | The docs in this folder |
| **1. Setup** ✅ | Week 1, day 1 | Install JDK 21; set up `pyproject` with uv; ruff, pre-commit, pytest; Spark fixture; `git init` | `pytest` runs a Spark smoke test |
| **2. Ingest and integrate** ✅ | Week 1, days 2–3 | Download script; explicit schemas; clean codes; join; write Parquet | Row and uniqueness invariants pass; missingness report |
| **3. Benchmark and exploratory analysis** ✅ | Week 1, days 4–5 | Weighted mean and replicate standard error; charts by age, sex, employment, weekday/weekend, state; respondent count per state | Matches BLS to within ±0.01 hours |
| **4. Bias and raking** ✅ | Week 2, days 1–2 | Skewed sampler; IPF; cross-check against `balance`; trimming; Monte Carlo over 200 draws | Table showing "bias fell from X to Y minutes" |
| **5. Imputation** ✅ | Week 2, day 3 | Masking framework; 4–5 methods; grid of 3 rates × 2 mechanisms × 20 seeds | Table of RMSE and bias |
| **6. Fusion** ✅ | Week 2, day 4 | PCA (scree plot); KNN fusion; baselines | Fused vs real TV: RMSE and distribution checks |
| **7. Small-area estimation** ✅ | Week 2, day 5 to week 3, day 1 | Census covariates; direct estimates; Fay–Herriot REML; pseudo-truth test | Shrinkage plot and comparison table |
| **8. Delivery** ✅ | Week 3 | Tableau extracts and build guide; README with results; Makefile; CI; resume bullets | Done locally; GitHub push and Tableau publishing are the owner's steps |

## Decisions already made (from research)
1. Use the **`TUFINLWGT`** weight, not `TUFNWGTP`, which appears only in the multi-year files. TV = `t120303 + t120304`.
2. Take state and region (`GESTFIPS`, `GEREG`) and income (`HEFAMINC`) **only from atuscps**, filtered to `TULINENO==1`.
3. Never reweight by day of week. The official weights already balance the oversampled weekends.
4. Raking controls are the weighted ATUS totals. Using the same truth source keeps the bias comparison clean.
5. Spark handles ingestion and features. pandas and sklearn handle the stats on about 25k rows. The README explains why.
6. Write IPF and Fay–Herriot ourselves and check them against libraries (`balance`, `svy`/`svy-sae`). This shows the maths and adds testability.

## Open questions: resolved
- **Year range:** kept 2021–2023 as briefed (adding 2024 is a one-line change in `download_atus.py` and `build_analysis_table.py`).
- **Census API key:** not needed. The keyless Census population-estimates file supplies age-structure covariates; `CENSUS_API_KEY` optionally adds ACS variables.
- **Python:** 3.12 (not 3.11) because `balance` requires it.
- **Repository name and GitHub account:** still open, for the owner's push.
