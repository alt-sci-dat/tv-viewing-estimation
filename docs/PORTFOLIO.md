# Portfolio material

## Resume bullets (pick 3–4)

**TV Viewing Estimation from Survey Data** · PySpark, scikit-learn, SciPy, Tableau · [github link]

- Built a PySpark pipeline that integrates four BLS American Time Use Survey files (25.8k respondents,
  2021–2023) into partitioned Parquet with schema, uniqueness and 1,440-minute diary checks;
  survey-weighted TV estimates reproduce published BLS figures to 0.01 h/day with replicate-weight SEs.
- Simulated skewed volunteer panels and corrected them with a from-scratch IPF raking implementation
  (validated against Meta's `balance`), cutting bias from +47 to +1 min/day (98%) while tracking
  design effect and effective sample size; showed that omitting a selection variable leaves 10+ min of bias.
- Benchmarked mean, KNN, MICE and gradient-boosting imputation under MCAR/MAR at 10–30% missingness;
  gradient boosting with predictive mean matching cut population-mean bias from +31 to −0.5 min and
  preserved the zero-inflated distribution (Wasserstein 146 → 7).
- Fused TV minutes onto a separate survey panel with PCA (22 → 15 dims) + KNN donor matching within
  exact strata: −1.0 min mean bias with the TV–age relationship intact, plus a conditional-independence
  diagnostic exposing what fusion cannot recover.
- Implemented an area-level Fay–Herriot small-area model (own REML, Prasad–Rao MSE, benchmarking)
  with Census covariates, halving state-level error in a pseudo-truth test (26.7 → 12.7 min) and
  median CV for small states (12% → 6%); published results in a Tableau Public dashboard.

One-line version: *Survey-statistics pipeline on ATUS microdata (PySpark, raking, imputation, data
fusion, Fay–Herriot SAE) that matches BLS benchmarks and removes up to 98% of sample-skew bias.*

## GitHub repository

- **Name:** `tv-viewing-estimation`
- **Description:** Estimating US TV viewing from ATUS survey microdata: PySpark integration, raking,
  imputation, PCA+KNN data fusion, Fay–Herriot small-area estimation, Tableau dashboard.
- **Topics:** `survey-statistics`, `pyspark`, `small-area-estimation`, `raking`, `imputation`,
  `data-fusion`, `statistical-matching`, `audience-measurement`, `tableau`, `atus`
- Pin the repo; use `reports/figures/raking_bias_by_scenario.png` or `sae_shrinkage.png` as the
  social preview image.

## Talking points (interview)

1. **Why weighted?** ATUS oversamples weekends; the unweighted mean is 24 min too high.
2. **Leakage:** a diary sums to 1,440 minutes, so naive imputation "predicts" TV by subtraction.
   I restricted features and enforce it in code.
3. **Accuracy vs distribution:** the best-RMSE imputer gave nobody zero TV; PMM trades unit error for
   correct reach, which is what audience metrics need.
4. **Raking is only as good as its margins:** correcting age alone over-corrected an
   older-and-richer panel until income was added.
5. **Shrinkage is a bias–variance trade:** Fay–Herriot pulls Alaska (n = 59, γ = 0.10) toward the
   regression but leaves California (γ ≈ 0.82) close to its direct estimate.
