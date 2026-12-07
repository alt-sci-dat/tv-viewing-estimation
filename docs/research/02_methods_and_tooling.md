# Research 02 — Methods & Tooling (checked Dec 2026)

Items marked **UNVERIFIED** need confirming before we depend on them.

## 1. PySpark (local, macOS Apple Silicon)
- `pyspark` **4.3.0** (Oct 2026). It needs Python >=3.11 (3.11–3.14 supported). Install with `pip install "pyspark[sql,pandas_on_spark]"`.
  - It requires **pandas >=2.2,<3.0** and pyarrow >=18. Pin pandas <3.
- **Java 17 or 21 only.** This machine has **Java 24**, so install an arm64 JDK 17 or 21:
  - `brew install openjdk@17` (or Temurin 21).
  - Then `export JAVA_HOME=$(/usr/libexec/java_home -v 17)`.
- Use a plain venv or uv. Don't mix conda with pip.
- Config for small ATUS data on an 8 GB Mac:
  - `master("local[*]")`
  - `spark.driver.memory=3g` (set before the JVM starts)
  - `spark.sql.shuffle.partitions=8`
  - `spark.sql.execution.arrow.pyspark.enabled=true`
  - If bind errors appear, set `SPARK_LOCAL_IP=127.0.0.1`.

## 2. Raking / post-stratification
| Package | Status | Use |
|---|---|---|
| `balance` (Meta) | Active, 0.24.0 (Nov 2026) | `adjust(method="rake")`; `kish_deff_stats`; covariate-balance diagnostics |
| `svy` (successor of samplics) | Active, 2026.0 | `weighting.rake(controls=...)`, trimming, and SDR/BRR/jackknife replicate weights |
| `weightipy` | Small, maintained | RIM weighting |
| `ipfn` | Stale (2021) | Avoid |
| Hand-rolled IPF | — | About 20 lines. Keep it as a reference implementation and unit test. |

**Decision:** hand-rolled IPF in `src/` (shows the maths), cross-checked against `balance` (or `svy`).

**Metrics:**
- Bias = estimate − official weighted benchmark.
- % bias removed.
- Kish deff = 1 + CV²(w); ESS = n/deff.
- Absolute standardized mean differences on variables we **did not** rake on (an honest check).
- Trimming trade-off: cap at the 1st/99th percentile or median + k·IQR, then re-rake.

## 3. Imputation
- scikit-learn 1.9.x: `SimpleImputer`, `KNNImputer` and `IterativeImputer` (MICE-style).
  - Up to 1.9, `IterativeImputer` still needs `from sklearn.experimental import enable_iterative_imputer`.
- `miceforest` 6.x (LightGBM MICE). 2026 version **UNVERIFIED**.
- Model-based: a `HistGradientBoostingRegressor` per column (handles NaN natively).

**Experiment design:**
1. Start from complete cases.
2. Masks: MCAR, MAR (logistic in age or employment) and an optional MNAR stress test.
3. Rates of 10/20/30% × 10–20 seeds.
4. Score masked cells only: RMSE/MAE for numeric, accuracy/macro-F1 for categorical.
5. Also report the bias in the downstream weighted mean TV minutes, and KS/Wasserstein for distribution preservation.
6. Report mean ± SD across seeds.

## 4. Statistical matching / data fusion
1. Standardize numerics and one-hot the categoricals.
2. Reduce with PCA, or with FAMD via `prince` for mixed data (version **UNVERIFIED**).
3. Match with `NearestNeighbors` (k=1 or k=5 mean).
4. Optionally match within strata (sex × age group) or cap donor reuse (`linear_sum_assignment` / POT).

**Evaluation:**
- RMSE/MAE against the true minutes.
- KS / Wasserstein on the distribution.
- Preservation of correlations (Frobenius norm).
- Weighted mean bias.
- Baselines: no-PCA KNN, random hot-deck, cell-mean.

**Industry tie-in:**
- Nielsen *Big Data + Panel* calibrates set-top-box and smart-TV data (about 45M households) to a people panel of about 42k households. It was MRC-accredited in Jan 2025.
- Nielsen–GWI Fusion links its TV panel with GWI's consumer survey panel.

## 5. Small-area estimation (Fay–Herriot)
- **Direct:** a Hajek weighted mean per state, with variance from 160 SDR replicate weights. The formula Var = 4/160·Σ(θ_r−θ)² must be confirmed in the ATUS User's Guide.
- **Model:** area-level FH EBLUP. Options:
  - `svy-sae` (pre-1.0, **UNVERIFIED**).
  - A hand-rolled REML with scipy (preferred: transparent and testable).
  - PyMC hierarchical model as a Bayesian cross-check.
  - statsmodels `MixedLM` is unsuitable because the ψᵢ are known.
- **Covariates:** ACS 5-year from the Census API (free key):
  - state median age and % 65+ (S0101, **UNVERIFIED** IDs);
  - broadband share (S2801);
  - % employed and median income.
- **Evaluation:**
  - Shrinkage plot.
  - CV(direct) vs CV(EBLUP).
  - Benchmark to the national total.
  - Pseudo-truth test: subsample large states down to a small n and check whether FH recovers their full-sample direct estimate.

## 6. Tableau Public
- Free. Desktop Public Edition runs on Mac, and web authoring also works.
- Extracts only. Accepts CSV/Excel. Limit is 15M rows, which isn't a constraint here.
- Publish with File → Save to Tableau Public.
- In the README, embed a **linked screenshot**, since GitHub strips iframes.

## 7. Repo hygiene
- `pyproject.toml` with uv plus an exported `requirements.txt` (the JD asks for one).
- ruff (lint + format), pre-commit, and nbstripout.
- pytest with a session-scoped local SparkSession fixture and `pyspark.testing.assertDataFrameEqual`.
- Mark Spark tests `@pytest.mark.spark`.
- CI: GitHub Actions with `actions/setup-java@v4` (Java 17).
