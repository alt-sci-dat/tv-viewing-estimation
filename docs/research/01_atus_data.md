# Research 01: ATUS Data (checked Dec 2026)

Primary source: the ATUS User's Guide (Sept 2026), https://www.bls.gov/tus/atususersguide.pdf. Index of data files: https://www.bls.gov/tus/data.htm.
Items marked **UNVERIFIED** must be checked against the codebook once we have downloaded it.

## 1. Files to download (single-year, 2021–2023)
URL pattern: `https://www.bls.gov/tus/datafiles/<file>-<YYYY>.zip`. Each zip holds one CSV `.dat` file with a header row.

| File | Grain | Key | Size per year | Used for |
|---|---|---|---|---|
| `atusresp` | 1 row per respondent | TUCASEID, TULINENO=1 | ~0.6 MB | interview info, weight, labour force, diary day |
| `atussum` | 1 row per respondent | TUCASEID | ~0.5 MB | **TV minutes** (t120303, t120304) and basic demographics |
| `atuscps` | 1 row per household member, **includes non-respondents** | TUCASEID, TULINENO | ~6.5 MB | **state (GESTFIPS), region (GEREG), family income (HEFAMINC)** |
| `atusrost` | 1 row per household member | TUCASEID, TULINENO | ~0.1 MB | household composition (optional) |
| `atuswgts` | 1 row per respondent | TUCASEID | ~10 MB | 160 replicate weights for standard errors |

Codebooks (2023):
- Interview: https://www.bls.gov/tus/dictionaries/atusintcodebk23.pdf
- CPS: https://www.bls.gov/tus/dictionaries/atuscpscodebk23.pdf
- Lexicon: https://www.bls.gov/tus/lexicons/lexiconnoex2023.pdf

2024 and 2025 data are also released. The 2003–2025 multi-year files are at `datafiles-0325.htm`.

## 2. Join logic (the survey-integration step)
```
atussum  (TUCASEID)                                    1 row/respondent
  ⋈ atusresp (TUCASEID, TULINENO=1)                    1:1
  ⋈ atuscps  filter TULINENO==1 → (TUCASEID)           1:1
  ⋈ atuswgts (TUCASEID)                                1:1  (SE step only)
  ∪ across years 2021, 2022, 2023
```
- Filter atuscps to `TULINENO == 1` **before** joining. Otherwise the join multiplies rows by household size. TRATUSR=1 marks ATUS respondents.
- The CPS variables were collected 2 to 5 months before the ATUS diary day, so they are slightly stale.
- Data-quality assertions:
  - row count after the join equals the row count of atussum;
  - no duplicate TUCASEID;
  - every respondent has a weight.

## 3. Target variable
`tv_min = t120303 + t120304`, where t120303 is "TV and movies (not religious)" and t120304 is "Television (religious)".
- The coding lexicon did not change for 1203xx between 2021 and 2023. Streaming has been counted under 120303 since 2020.
- Only the primary activity is coded, so TV watched while doing something else is not counted. The variable is zero-inflated and right-skewed.

## 4. Weights (this corrects the project brief)
- **The single-year files for 2021+ use `TUFINLWGT`.** `TUFNWGTP` exists only on the multi-year files, and `TU20FWGT` only for 2020.
- Official estimate = Σ(w·tv_min) / Σ(w) (Hajek weighted mean). Divide by 60 to get hours.
- **Day-of-week design:** 10% of the sample is assigned to each weekday and 25% to each weekend day. The weights already restore the 5/7 vs 2/7 balance, so we must **not** reweight by `TUDIARYDAY` ourselves.
  - Implication for the bias experiment: an *unweighted* mean is itself biased, because weekends are over-represented.
- **Standard errors:** Var = (4/160) · Σᵣ (θ̂ᵣ − θ̂)², with θ̂ᵣ computed from replicate weights `FINLWGT001`–`FINLWGT160`.

## 5. Variables

| Variable | File | Meaning / codes |
|---|---|---|
| TUCASEID | all | Case ID. The first 6 digits are YYYYMM, so year and month can be taken from it. |
| TUFINLWGT | resp, sum | Final weight |
| t120303, t120304 | sum | TV minutes |
| TEAGE | sum, rost | Age 15–85. 80–84 is topcoded to 80 and 85+ to 85. |
| TESEX | sum | 1 = male, 2 = female |
| TELFS | sum, resp | 1 = employed at work, 2 = employed absent, 3 = unemployed (layoff), 4 = unemployed (looking), 5 = not in labour force |
| PTDTRACE | sum, cps | 1 = White, 2 = Black, 3 = American Indian/Alaska Native, 4 = Asian, 5 = Hawaiian/Pacific Islander, 6+ = multiple races |
| PEHSPNON | sum, cps | 1 = Hispanic, 2 = not Hispanic |
| PEEDUCA | sum, cps | 31–46 (39 = high-school graduate) |
| GTMETSTA | sum, cps | 1 = metro, 2 = non-metro, 3 = not identified |
| **GESTFIPS** | **cps only** | State FIPS code (11 = DC) |
| **GEREG** | **cps only** | 1 = Northeast, 2 = Midwest, 3 = South, 4 = West |
| **HEFAMINC** | **cps only** | 16 family-income brackets (top bracket UNVERIFIED) |
| TRNUMHOU | resp | Household size |
| TRCHILDNUM | sum, resp | Number of household children under 18 |
| TUDIARYDAY | sum, resp | 1 = Sunday … 7 = Saturday |
| TRHOLIDAY | sum, resp | 1 = holiday. BLS groups holidays with weekends. |

**Missing-value codes:** −1 = blank, −2 = don't know, −3 = refused. Activity minutes are 0, never missing.
- Natural missingness is mostly in HEFAMINC, education and labour-force detail.
- tv_min is never missing. That is why the imputation study hides values on purpose.

## 6. Ground-truth benchmarks (BLS Table 1, "Watching TV", population aged 15+)

| Year | Hours per day | Minutes per day | Respondents |
|---|---|---|---|
| 2021 | 2.86 | ~172 | ~9,000 |
| 2022 | 2.79 | ~167 | ~8,100 |
| 2023 | 2.67 | ~160 | ~8,500 |
| 2024 | 2.60 | ~156 | ~7,700 |
| 2025 | 2.61 | ~157 | ~6,100 |

**Acceptance test:** our TUFINLWGT-weighted estimate must match BLS to ±0.01 hours for every year.

## 7. Caveats that shape the design
1. **States are thin.** The sample is allocated in proportion to population, and BLS says state samples "often do not support analysis". Small states and DC may have fewer than 50 respondents over 3 years. That makes them a good fit for small-area estimation. Exact counts per state are UNVERIFIED; we will compute them in notebook 01.
2. 2020 is excluded because of the pandemic collection gap. 2025 has a gap from the October–November government shutdown. Using **2021–2023** avoids both.
3. The universe is the civilian, non-institutional population aged 15+.
4. BLS suppresses low-reliability estimates. We should flag estimates with CV > 30% or n < 30 in the dashboard.
