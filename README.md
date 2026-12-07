# TV Viewing Estimation from Survey Data

How many hours of TV does the US population watch per day, and how do you get a trustworthy
answer when the sample is skewed, values are missing, the measure lives in a different panel,
or the area of interest has only 59 respondents?

This project answers that with **American Time Use Survey (ATUS) 2021–2023 microdata**
(25,771 diaries). It reproduces the official BLS figures exactly, then works through the four
problems audience-measurement teams face every day:

| Problem | Method | Headline result |
|---|---|---|
| Survey integration at scale | **PySpark** load → clean → join of 4 BLS files → Parquet | 25,771 respondents, 0 duplicate keys; matches BLS to 0.01 h (2.86 / 2.79 / 2.67 h) |
| Skewed (volunteer-style) samples | **Raking (IPF)** vs post-stratification and trimming, 200 Monte Carlo panels | Bias **+47.2 → +1.0 min/day** (98% removed); cross-checked against Meta's `balance` |
| Missing values | Mean / group mean / **KNN / MICE / gradient boosting + PMM** under MCAR and MAR | Mean imputation biases the population mean by **+30.8 min**; GBM + PMM **−0.5 min** and keeps the distribution |
| Measure in a different panel | **Data fusion**: PCA (22 → 15 dims) + KNN donor matching with exact strata | Mean bias **−1.0 min**, age–TV correlation preserved (0.30 vs 0.30) |
| Tiny state samples | **Small-area estimation**: Fay–Herriot EBLUP (own REML) + Census covariates | Error at n = 60 **26.7 → 12.7 min** (−52%); median CV of small states **12.0% → 5.8%** |
| Communicating it | **Tableau Public** dashboard from tidy extracts | KPI tiles, age × year, weekday × age heatmap, state map with direct/model toggle, bias before/after |

Tableau Public dashboard: _link to be added after publishing_ (build guide: [dashboard/README.md](dashboard/README.md)).

## Pipeline

```
BLS ATUS zips ──► scripts/download_atus.py ──► data/raw/ (+ sha256 manifest)
                                                  │
                     PySpark (src/tvest/ingest.py, features.py)
     atusresp ─┐                                  │
     atussum  ─┼─ TUCASEID join, CPS TULINENO==1, │ reserve codes → null, 1,440-min check
     atuscps  ─┘                                  ▼
     atuswgts ─── 160 replicate weights ──► data/processed/atus_analysis (Parquet, by year)
                                                  │
                       pandas / scikit-learn / SciPy (25k rows)
       ┌───────────────┬───────────────┬──────────┴────┬────────────────┐
  estimate.py     weighting.py      impute.py      fusion.py          sae.py ◄── Census popest
  weighted mean,  skewed panels,    masks, 8       PCA + KNN          Fay–Herriot,
  SDR replicate   IPF raking,       imputers,      matching, CIA      REML, Prasad–Rao,
  variance        deff / ESS        scoring        check              benchmarking
       └───────────────┴───────────────┴───────────────┴────────────────┘
                                                  │
                         export.py ──► dashboard/data/*.csv ──► Tableau Public
```

**Why Spark for ingestion but pandas for statistics?** The raw files are fixed-schema text
that benefits from explicit schemas, typed casts, distributed joins and partitioned Parquet,
which is the same code that would scale to a full people-meter panel. After the join the
analysis table is 25,771 rows × 48 columns (plus 160 replicate weights); replicate-weight variance, IPF, REML and KNN are
faster and easier to test in NumPy/scikit-learn than as Spark UDFs.

## Methods in brief

- **Estimation.** Every estimate uses the final weight `TUFINLWGT`; standard errors use the 160
  successive-difference replicate weights, Var = 4/160 · Σ(θ̂ᵣ − θ̂)². TV = activity codes
  120303 + 120304. Weekends are oversampled by design, so unweighted means are biased (+24 min).
- **Raking.** Simulated volunteer panels are drawn with selection probability ∝ weight · exp(η)
  that favours older and/or higher-income people. Weights are raked to population margins
  (age, sex, region, ± income) and compared with post-stratification and trimmed raking on
  bias, RMSE, Kish design effect and effective sample size.
- **Leakage guard.** A diary sums to 1,440 minutes, so TV can be rebuilt by subtraction from the
  other activity groups. Imputation and fusion use only demographics, calendar, work and sleep
  minutes (and income for fusion); `design_matrix` raises if a leaky column slips in.
- **Imputation.** TV minutes and income are hidden at 10/20/30% under MCAR and MAR (10 seeds).
  Scored on RMSE, MAE, Wasserstein distance, SD ratio and bias of the weighted population mean.
- **Fusion.** Panels split at random or by year; scaler and PCA are fitted on donors only.
  Mean-of-k vs random-donor matching, optional exact strata; the conditional-independence
  check compares TV correlations with variables outside the matching set.
- **Small-area estimation.** Direct state means → GVF-smoothed sampling variances →
  Fay–Herriot EBLUP with σ²ᵤ by REML (boundary at 0 handled), Prasad–Rao MSE, ratio
  benchmarking to the national estimate, and a pseudo-truth subsampling test.

## Results

### Key patterns (2021–2023, population 15+)

![TV by age](reports/figures/tv_by_age.png)

- TV time rises from about 2.0 h/day (ages 15–44) to 4.7 h/day (75+). Age is the main driver.
- Weekends and holidays add about an hour: +52 min for women and +64 min for men.
- **State direct estimates are noisy.** Median CV is 6%, the maximum is 19% (Alaska, n = 59), and 8 states have n < 100. This is the motivation for the small-area model.
- **The unweighted sample mean overstates TV time by about 24 min.** Weekends are about 50% of sampled diaries but 30% of days in the population, and older people respond more. The survey weights correct this.

### Bias correction by raking (200 simulated volunteer panels, n ≈ 3,000)

| Panel skew | Unweighted bias | Raked on age + sex + region | Raked + income | deff (final) |
|---|---|---|---|---|
| None (control) | +0.2 min | +0.0 | +0.1 | 1.00 |
| Older | **+47.2** | **+1.0** (98% removed) | +0.9 | 1.89 |
| Older + higher-income | **+26.0** | −10.0 (overshoots) | **+0.2** (99% removed) | 2.33 |
| Higher-income | **−18.1** | −13.4 | **−0.7** (96% removed) | 1.72 |

![Raking bias by scenario](reports/figures/raking_bias_by_scenario.png)

Raking removes bias only when the raking variables capture how panelists were selected. If income is left out, the age correction exposes the opposing income skew. Our IPF implementation matches Meta's `balance` library to within 6×10⁻⁵ in the normalised weights.

### Missing-value imputation (TV minutes and income hidden at 10–30%, 10 seeds each)

Results at 30% missing under MAR (younger, employed people with weekday diaries more likely to be missing):

| Method | RMSE (min) | Bias of population mean | Wasserstein W₁ | SD ratio |
|---|---|---|---|---|
| Mean | 175.4 | **+30.8** | 145.5 | 0.0 |
| Group mean (age×sex×weekend) | 155.2 | +2.5 | 80.6 | 0.3 |
| KNN (k=10) | 153.7 | +6.3 | 61.0 | 0.5 |
| MICE (Bayesian ridge) | 148.6 | +2.5 | 59.0 | 0.5 |
| Gradient boosting | **144.0** | +2.0 | 65.0 | 0.5 |
| Gradient boosting + PMM | 192.6 | **−0.5** | **6.8** | 0.9 |

![Imputation trade-off](reports/figures/imputation_tradeoff.png)

Deterministic imputers predict individual values best, but they shrink the distribution: none of their imputed values is zero, while 26% of the hidden true values are. Predictive mean matching keeps both the mean and the distribution. That matters for reach and frequency metrics. Imputers cannot see the other activity groups: a diary sums to 1,440 minutes, so for 85% of respondents TV time could be rebuilt exactly from them.

Reproduce the grid (about 20 min): `uv run python scripts/run_imputation_experiment.py`

### Data fusion: PCA + nearest-neighbour statistical matching

Panel A (donors, TV known) and Panel B (recipients, TV hidden) come from a random 50/50 split (5 seeds) or a year split (A = 2021–22, B = 2023). Recipients receive TV minutes from their nearest donors in a PCA space fitted on donors only.

| Method (random split) | RMSE | KS | Mean bias | Reach (true 76%) | corr(TV, age) (true 0.30) |
|---|---|---|---|---|---|
| Random hot-deck | 272 | 0.01 | **+25.6** | 79% | 0.01 |
| Cell mean (sex×age×weekend) | **180** | 0.36 | −3.4 | 100% | 0.80 |
| KNN k=5 mean, PCA | 184 | 0.23 | +3.7 | 100% | 0.41 |
| KNN k=5 random donor, PCA | 239 | 0.02 | +4.0 | 78% | 0.25 |
| **KNN k=5 random donor, PCA + strata** | 238 | **0.02** | **−1.0** | 77% | **0.30** |

![Fusion CIA check](reports/figures/fusion_cia.png)

Averaging donors gives the lowest unit error, but it gives every recipient some TV (reach 100%). Drawing one real donor keeps the distribution. Fusion is only as good as its linking variables: correlations with variables outside the matching set shrink toward zero or flip sign (non-TV leisure: −0.20 → +0.08). This is the conditional independence assumption. Donors from 2021–22 overstate 2023 viewing by 12–17 min, so fusion donors need to be recent.

### Small-area estimation: state TV time

Direct state estimates are noisy: Alaska and Wyoming have 59 respondents each. An area-level **Fay–Herriot** model combines each state's direct estimate with a regression on external covariates. The covariates are Census Bureau population estimates of age structure (% 65+, % 15–24) plus region. σ²_u is fitted by our own REML implementation, which is tested against a brute-force likelihood grid. MSE uses the Prasad–Rao approximation, and the state estimates are benchmarked to the national total.

| Model | σ²_u | Pseudo-truth RMSE, direct (n = 60) | Pseudo-truth RMSE, EBLUP | Error reduction |
|---|---|---|---|---|
| Intercept only | 241 | 26.7 | 14.2 | 47% |
| Age structure | 152 | 26.7 | 13.6 | 49% |
| Region | 147 | 26.7 | 13.7 | 49% |
| **Age + region** | **81** | 26.7 | **12.7** | **52%** |

*Pseudo-truth test: each of the 22 states with n ≥ 500 is subsampled to 60 respondents (200 times), and the estimates are scored against that state's full-sample value.*

![State shrinkage](reports/figures/sae_shrinkage.png)

Covariates come from the keyless Census population-estimates file. Set `CENSUS_API_KEY` to add ACS income, education, employment and broadband.

## Repository layout

```
├── src/tvest/            spark, ingest, features, estimate, weighting, impute, fusion,
│                         covariates, sae, export, viz
├── scripts/              download_atus.py, build_analysis_table.py, run_imputation_experiment.py
├── notebooks/            01_ingest_and_integrate … 07_dashboard_export (outputs stripped)
├── tests/                70 tests: invariants, estimator maths, method behaviour (pytest -m spark for Spark)
├── reports/              figures/*.png and per-phase CSVs (eda, raking, imputation, fusion, sae)
├── dashboard/            data/*.csv extracts + Tableau build guide
├── data/external/        state_covariates.csv (Census popest, cached)
└── docs/                 research notes, REQUIREMENTS.md, PLAN.md, PORTFOLIO.md
```

## Reproduce

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and JDK 17 or 21 (on macOS it is found
via `/usr/libexec/java_home`; elsewhere set `JAVA_HOME`).

```bash
make setup                                    # uv sync --locked + pre-commit hooks
ATUS_CONTACT_EMAIL=you@example.com make data  # download ATUS (BLS asks for a contact email) + Spark build
make notebooks                                # run 01–07: figures, report CSVs, dashboard extracts
make test lint
```

`make experiments` re-runs the 20-minute imputation grid (notebook 04 reads the cached result).
Covariates come from the keyless Census population-estimates file; set `CENSUS_API_KEY` to add
ACS income, education, employment and broadband. CI runs lint, a lockfile/requirements check
and the full test suite (including Spark on JDK 21) on every push.

## Limitations

- **ATUS measures a single diary day per person**, so person-level "TV time" is noisy (24% of
  diaries have zero TV). Population means are robust; individual predictions are not.
- **The raking and imputation studies are simulations on real data.** The skew and missingness
  mechanisms are designed to be realistic, but a real volunteer panel can be selected on
  variables no margin captures; then no weighting removes the bias.
- **Fusion assumes conditional independence.** Correlations between TV and variables outside the
  matching set are attenuated, and donors from earlier years add 12–17 min of bias.
- **State covariates are limited to age structure and region** in the keyless setup; the
  benchmarked model is shrunk toward that regression, so states that differ for other reasons
  are pulled too far.
- Activity code 120303/120304 counts TV watched as a primary activity. Background TV during
  other activities is not counted, which is why ATUS is lower than meter-based ratings.

## Data and credits

US Bureau of Labor Statistics, American Time Use Survey microdata 2021–2023 (public domain);
US Census Bureau, Vintage 2023 population estimates. Microdata files are not redistributed;
`make data` downloads them.
