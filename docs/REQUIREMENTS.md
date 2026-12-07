# Requirements: TV Viewing Estimation from Survey Data

**Goal.** This project estimates daily TV minutes for the US population aged 15+ from ATUS microdata for 2021–2023, using the same problems Nielsen deals with:
- combining several survey files;
- correcting a sample that is not representative;
- filling in missing data;
- fusing panels;
- making estimates for small areas.

Every method is checked against a known truth: either the official BLS-weighted estimate or values we hid on purpose.

Research behind these decisions: [01_atus_data.md](research/01_atus_data.md) and [02_methods_and_tooling.md](research/02_methods_and_tooling.md).

---

## R0 Environment
- Python 3.12–3.14 in a uv venv (3.12 is the floor because `balance` needs it).
- `pyspark` 4.x, plus pandas below 3 and pyarrow 18 or newer.
- **JDK 17 or 21.** The Java 24 currently installed is not supported by Spark.
- Must run on a laptop with 8 GB RAM using `local[*]` and `driver.memory=3g`.
- The raw data (about 25 MB zipped) is downloaded by a script and never committed.

## R1 Ingestion and integration (Spark)
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R1.1 | `scripts/download_atus.py` fetches atusresp, atussum, atuscps and atuswgts for 2021–2023, and checks the files against stored checksums | Running it twice re-downloads nothing |
| R1.2 | Load all CSVs in PySpark with an explicit schema | No schema inference on the key columns |
| R1.3 | Filter CPS to `TULINENO==1`, then join sum ⋈ resp ⋈ cps on TUCASEID and union the years | Rows equal atussum rows; TUCASEID is unique; no weights are null |
| R1.4 | Turn codes −1, −2 and −3 into nulls, and record how much is missing in each column | Missingness report saved |
| R1.5 | Derived features: `tv_min`, `year` (from TUCASEID), `weekend` (Sat/Sun or holiday), `age_grp`, `region`, `state`, income band, education band, other activity totals (sleep, work, socialising and others) | Covered by unit tests |
| R1.6 | Write the analysis table as Parquet, partitioned by year | — |

## R2 Benchmark ("truth")
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R2.1 | Weighted mean TV per year using `TUFINLWGT`, with SE from 160 replicate weights: Var = 4/160·Σ(θr−θ)² | Matches the BLS figures 2.86, 2.79 and 2.67 hours to within ±0.01 |
| R2.2 | Exploratory analysis of TV time by age, sex, employment, weekday vs weekend, region and state | Charts in notebook 02 |

## R3 Sampling bias and raking
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R3.1 | Draw a skewed "volunteer panel" (n≈3,000), with selection probability rising with age and income (logistic), seeded | Its age and income distributions differ visibly from the population |
| R3.2 | Population margins (age group × sex × region) taken from the summed `TUFINLWGT`. These stand in for CPS controls. | Margins sum to the weighted N |
| R3.3 | Raking by iterative proportional fitting (our own code), checked against `balance` | Weights hit the margins to within 1e-6, and agree with the library to within 1e-3 |
| R3.4 | Report: unweighted bias → raked bias (minutes), % of bias removed, Kish deff, ESS, and the effect of weight trimming | A results table, plus a ±SE band from repeating the draw 200 times |
| R3.5 | Variant that also rakes on income, to show what happens when the selection variable is left out of the raking | — |

## R4 Missing-value imputation
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R4.1 | Hide `tv_min` (and optionally HEFAMINC) under MCAR and MAR at 10%, 20% and 30%, with 20 seeds each | — |
| R4.2 | Methods: mean (overall and by group), KNN, MICE (`IterativeImputer`), and a model-based method (`HistGradientBoosting`, or miceforest) | All fitted without leaking the hidden values |
| R4.3 | Metrics on hidden cells only: RMSE and MAE, the bias this causes in the weighted mean, and Wasserstein distance | Table and chart of mean ± SD over seeds |

## R5 Data fusion (statistical matching)
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R5.1 | Split into Panel A (donors, TV known) and Panel B (recipients, TV hidden). Default split: random 50/50. Alternative: by year. | — |
| R5.2 | Standardise numeric features, one-hot encode categoricals, then run PCA keeping about 90% of the variance (scree plot) | — |
| R5.3 | KNN matching (k=1 and k=5) in PCA space, optionally within sex × age-group strata | — |
| R5.4 | Compare against baselines: random hot-deck, cell means, and KNN without PCA | RMSE, KS/Wasserstein and weighted-mean bias, all against the true TV minutes in Panel B |

## R6 Small-area estimation
| ID | Requirement | Acceptance criterion |
|---|---|---|
| R6.1 | Direct state estimates for 51 states (2021–2023 pooled), with replicate-weight SE, n and CV | — |
| R6.2 | Area-level covariates: Census population-estimates age structure (% 65+, % 15–24, age shares) plus region; ACS 5-year income, education, employment and broadband when `CENSUS_API_KEY` is set | Cached CSV (`data/external/state_covariates.csv`) |
| R6.3 | Fay–Herriot EBLUP fitted by REML that we implement ourselves, cross-checked against `svy-sae` or R `sae` if available | — |
| R6.4 | Evaluation: shrinkage plot, CV(direct) vs MSE(EBLUP), benchmarking to the national total, and a **pseudo-truth test** (shrink large states' samples to small n and check which estimator recovers the full-sample value) | — |

## R7 Delivery
- **R7.1 Tableau.** Export tidy CSVs to `dashboard/`: TV by age, state (direct and SAE, with CV flags) and weekday; and bias before and after weighting. Publish to Tableau Public and link it from the README.
- **R7.2 Notebooks.** One notebook per step, `notebooks/01..07`. They contain no logic, only calls into `src/tvest`.
- **R7.3 Tests.** pytest covering:
  - join row-count invariants;
  - missing-code cleaning;
  - IPF convergence on a toy example;
  - the weighted-mean and replicate-SE formulas;
  - Fay–Herriot shrinkage limits (ψ→0 gives the direct estimate; ψ→∞ gives the synthetic estimate).
- **R7.4 Docs.** README covering method, results tables, limitations and how to reproduce. Plus `requirements.txt` (exported from `pyproject.toml`), ruff, pre-commit, nbstripout, and GitHub Actions CI with Java 17.

## Non-goals
- No production pipeline or cloud deployment. Databricks is not required.
- Unit-level small-area models such as Battese–Harter–Fuller are out of scope; they are a possible extension.
- No causal claims about TV viewing.

## Risks
| Risk | Mitigation |
|---|---|
| BLS blocks scripted downloads | Send a browser-like User-Agent, or download by hand and run checksums |
| State n is too small for some states | This is the point of the small-area step; flag estimates with n<30 or CV>30% |
| The answer depends on the shape of the skew | Run two or three skew scenarios |
| Spark is overkill for about 25k rows | Use Spark for ingestion and feature building (where the job description asks for it) and pandas/sklearn for modelling, and explain why in the README |

---

## Status (Phase 8 complete)

| Req | Status | Evidence |
|---|---|---|
| R0 | ✅ | Python 3.12, PySpark 4 on JDK 21, `uv sync --locked`, CI |
| R1 | ✅ | `ingest.py`, `features.py`, `tests/test_ingest.py`, `reports/missingness.csv` |
| R2 | ✅ | BLS benchmark matched (2.86 / 2.79 / 2.67 h); notebook 02 |
| R3 | ✅ | `weighting.py`, notebook 03, `balance` cross-check |
| R4 | ✅ | `impute.py`, `scripts/run_imputation_experiment.py`, notebook 04 |
| R5 | ✅ | `fusion.py`, notebook 05 |
| R6 | ✅ | `covariates.py`, `sae.py`, notebook 06. The keyless popest file replaced ACS as the default because the Census API now requires a key |
| R7 | ✅ (publishing pending) | `export.py`, notebook 07, `dashboard/README.md`; Tableau Public publishing and the GitHub push need the owner's accounts |
