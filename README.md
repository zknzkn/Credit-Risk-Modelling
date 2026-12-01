# Probability of Default (PD) Modelling: Scorecard, Challenger, Strategy and IFRS 9 ECL

An end-to-end credit risk project on the **Home Credit Default Risk** dataset. It builds an interpretable **WoE logistic-regression scorecard** (champion), benchmarks it against a **LightGBM challenger**, calibrates the probabilities, and uses the result for **cut-off strategy analysis** and an illustrative **IFRS 9 expected credit loss (ECL)** calculation.

> **Status:** portfolio / learning project. LGD, EAD and the profit and ECL figures rest on stated, illustrative assumptions (see [Limitations](#limitations)). It is not a production or regulatory model.

---

## Contents

1. [Project goals](#project-goals)
2. [Data](#data)
3. [Methodology](#methodology)
4. [Results](#results)
5. [Repository structure](#repository-structure)
6. [Getting started](#getting-started)
7. [Key design decisions](#key-design-decisions)
8. [Limitations](#limitations)
9. [Possible extensions](#possible-extensions)

---

## Project goals

- Build a PD model that is **accurate, calibrated and explainable** (scorecard points, reason codes).
- Follow a **leakage-free workflow**: every fitted step (binning, selection, calibration) is learned on train only.
- Quantify what a more complex model is worth: **champion vs challenger at equal approval rates**, with paired bootstrap confidence intervals.
- Extend PD to **expected loss** under illustrative EAD/LGD assumptions and an IFRS 9 staging and scenario overlay.

## Data

Source: [Home Credit Default Risk (Kaggle)](https://www.kaggle.com/c/home-credit-default-risk). The raw files are not included in this repository. Download them to `data/raw/`.

| Table | Level | Use |
|---|---|---|
| `application_train.csv` | one row per loan (`SK_ID_CURR`) | main table, target `TARGET` (1 = payment difficulties) |
| `bureau.csv` | many per customer | credit bureau history, aggregated to customer level |
| `bureau_balance.csv` | many per bureau credit | monthly status, aggregated to bureau credit, then to customer |
| `installments_payments.csv` | many per customer | days-past-due, used for the IFRS 9 staging proxy |

`TARGET` is a payment-difficulty flag, not a Basel default with a workout. There are no recovery cash flows, so LGD cannot be modelled from this data.

## Methodology

```
raw tables
   │  aggregate secondary tables to one row per SK_ID_CURR (no target used)
   ▼
modelling table ──► stratified split 60/20/20 (train / validation / test)
   │
   ▼  fitted on TRAIN only
WoE binning (scorecardpy) ─► single-bin removal ─► IV filter ─► correlation + VIF
   │
   ▼
Logistic regression (Optuna, stratified 5-fold CV)  ──►  scorecard points
   │                                                          │
   │                                                          ▼
   │                                                  PSI, Gini/KS, segments
   ▼
Calibration check (decile table, calibration curve, Brier) ─► recalibrate only if needed
   │
   ├─► Challenger: LightGBM on raw features (calibrated for fair comparison)
   ▼
Cut-off and strategy analysis ─► EAD / LGD assumptions ─► IFRS 9 ECL extension
```

### 1. Feature engineering from secondary tables

- `bureau_balance` is aggregated to **one row per `SK_BUREAU_ID`** (months in arrears, worst status, recent 6/12-month windows, latest status). `C` and `X` statuses are not treated as zero days past due.
- This is joined into `bureau`, which is then aggregated to **one row per `SK_ID_CURR`**: credit counts, active vs closed, debt and limit ratios, overdue amounts and days, history length, recent openings, and active-only and recent-only subsets.
- A `HAS_BUREAU` flag is added. Count features are filled with 0 for customers with no bureau record. Amount and ratio features stay as NaN so WoE gives them their own bin.
- All `DAYS_*` fields are relative to the application date, so the data is already point-in-time.

### 2. Splitting

- Stratified on `TARGET` with a fixed seed, in two steps (80/20, then 75/25 of the remainder).
- Default rates are checked to be near-identical across the three sets.
- The index is never reset, so raw rows can be recovered with `df.loc[train.index]` (needed for `scorecard_ply`).
- Validation is used for tuning and model selection. **Test is used once, at the end.**

### 3. WoE binning and variable selection (train only)

- `sc.woebin` fitted on train, applied to validation and test with the same bins.
- Columns with a single bin are removed.
- Selection by **IV** (weak variables dropped, suspiciously strong ones checked for leakage), then **pairwise correlation and iterative VIF** (one variable removed at a time).
- High-missing columns (e.g. above 70%) are not dropped automatically. They are reviewed by IV and the default rate of the missing bin.

### 4. Champion model: WoE logistic regression

- `class_weight=None`, to keep probabilities calibrated.
- **Optuna** with stratified 5-fold CV on train tunes penalty and `C`, scored by ROC-AUC.
- Coefficients are checked for the expected sign and stability.
- The model is converted to a **scorecard** (`points0=600`, `odds0` = portfolio bad:good odds, `pdo=50`).

Score conversion:

```
B = pdo / ln(2)
A = points0 + B * ln(odds0)
Score = A - B * ln(odds)            # ln(odds) = ln(p / (1 - p)), not p itself
PD    = 1 / (1 + exp((Score - A) / B))
```

`sc.scorecard_ply` takes **raw** feature values. The manual score, built from the model log-odds on WoE data, should match the package score to within a few points of rounding.

### 5. Challenger model: LightGBM

- Trained on the raw features, tuned with `BayesSearchCV` or Optuna.
- **No `is_unbalance` or `scale_pos_weight`.** Class re-weighting inflates predicted PDs and breaks calibration. Ranking (AUC) is largely unaffected, so it is easy to miss.
- Probabilities are calibrated on held-out data (Platt scaling preferred with limited defaults) before any expected-profit comparison.

### 6. Validation and diagnostics

| Check | Purpose |
|---|---|
| Gini / AUC and KS on train, validation, test | Discrimination and overfitting |
| Decile calibration table, calibration curve, Brier score and skill score | Probability quality |
| Overall mean predicted PD vs observed default rate | Level calibration |
| PSI of score and of each model variable | Population stability across the sets |
| Segment table (counts, defaults, Gini, predicted vs observed) | Fairness of fit across sub-populations |
| Paired bootstrap | Confidence intervals on metrics and on the champion vs challenger gap |

There is no out-of-time sample, so temporal stability and cycle sensitivity are **not** tested.

### 7. Cut-off and strategy analysis

- Customers are ranked from safest to riskiest and "approve the top k%" is evaluated for every k. Approval rate is used as the common axis, so scorecard points and LightGBM probabilities are comparable.
- Outputs: approval rate vs bad rate, realised and expected profit curves, break-even PD, and a sensitivity grid.
- **Champion vs challenger at equal approval rates**: bad-rate difference in percentage points, defaults avoided per 10,000 applicants, and profit uplift, with 95% bootstrap ranges.
- The cut-off is chosen on validation and the final numbers are reported on test.

Illustrative profit per approved customer:

```
profit = (1 - PD) * margin * EAD  -  PD * LGD * EAD
break-even PD = margin / (margin + LGD)
```

### 8. EAD and LGD

- **LGD:** external benchmark of 45% (Basel F-IRB unsecured), with a 35/45/60% sensitivity. It is not modelled.
- **EAD:** base case `AMT_CREDIT`. Sensitivity case `AMT_CREDIT − k × AMT_ANNUITY` with a floor at 20% of the credit amount. `AMT_ANNUITY` appears to be on an annual scale (about 10 to 30% of annual income), but the data dictionary does not say, so this is stated as an assumption.

### 9. IFRS 9 ECL extension (illustrative)

- **Staging proxy** from `installments_payments`: stage 2 if 30+ DPD in the last 12 months, stage 3 if 90+ DPD.
- **ECL:** stage 1 = 12-month `PD × LGD × EAD`. Stage 2 = lifetime PD `1 − (1 − PD12)^T` (constant hazard). Stage 3 = `LGD × EAD`.
- **Scenario overlay:** PD multipliers 0.8 / 1.0 / 1.4 with weights 30 / 50 / 20, giving an ECL range and a probability-weighted figure. The multiplier is applied to PD before lifetime PD is computed, because lifetime PD is non-linear.

## Results

Fill these in after running the notebooks. Report test-set numbers.

| Metric | Champion (scorecard) | Challenger (LightGBM) |
|---|---|---|
| AUC (test) | _x.xxx_ | _x.xxx_ |
| Gini (test) | _xx.x%_ | _xx.x%_ |
| KS (test) | _xx.x%_ | _xx.x%_ |
| Brier score | _x.xxxx_ | _x.xxxx_ |
| Mean predicted PD vs observed | _x.xx% vs x.xx%_ | _x.xx% vs x.xx%_ |
| Bad rate at 80% approval | _x.xx%_ | _x.xx%_ |
| Defaults avoided per 10,000 applicants (95% range) | | _xx (xx to xx)_ |

Charts to add under `reports/figures/`: calibration curve, approval rate vs bad rate, profit curve, score distribution, and the ECL scenario range.

## Repository structure

```
.
├── data/
│   ├── raw/                  # Kaggle files (not tracked)
│   └── processed/            # aggregated modelling table, saved split IDs
├── notebooks/
│   ├── 01_eda_and_cleaning.ipynb
│   ├── 02_secondary_table_aggregation.ipynb
│   ├── 03_split_woe_selection.ipynb
│   ├── 04_champion_logistic_optuna.ipynb
│   ├── 05_scorecard_and_validation.ipynb
│   ├── 06_challenger_lightgbm.ipynb
│   ├── 07_calibration.ipynb
│   ├── 08_cutoff_strategy.ipynb
│   └── 09_ifrs9_ecl.ipynb
├── src/
│   ├── features.py           # bureau / bureau_balance aggregation
│   ├── woe.py                # binning and selection helpers
│   ├── scorecard.py          # score conversion
│   ├── calibration.py
│   ├── strategy.py           # strategy_curve, at_rate, bootstrap
│   └── ecl.py                # staging, lifetime PD, scenarios
├── reports/figures/
├── requirements.txt
└── README.md
```

Adjust to match your actual layout.

## Getting started

```bash
git clone <your-repo-url>
cd <your-repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Suggested `requirements.txt`:

```
pandas
numpy
scikit-learn
scorecardpy
statsmodels
optuna
lightgbm
scikit-optimize
matplotlib
scipy
```

Place the Kaggle CSVs in `data/raw/`, then run the notebooks in order. The split uses `random_state=42` and the train/validation/test IDs are saved to `data/processed/` so every model uses exactly the same rows.

## Key design decisions

- **Fit on train, apply everywhere.** Binning, WoE, imputation, selection and calibration are learned on train only. Validation is for tuning, and test is touched once.
- **No class re-weighting.** `class_weight='balanced'` and LightGBM's `is_unbalance` inflate PDs. Calibration matters for expected loss, pricing and provisioning.
- **One level of aggregation at a time.** `bureau_balance` → `bureau` → customer, with row counts asserted after every join.
- **Equal approval rate, not equal threshold.** This makes models on different score scales comparable and shows what an AUC gain is worth in business terms.
- **Paired bootstrap.** Both models are scored on the same resampled rows, so noise cancels and only the model difference remains.
- **Calibration is fixed only when it is broken.** If the portfolio-level gap is tiny and decile gaps are within sampling error, no recalibration is applied.

## Limitations

- **No out-of-time data.** Temporal stability, through-the-cycle behaviour and drift are untested. Calibration reflects the sample period only.
- **Selection bias.** Only approved applicants have outcomes, so "approval rate" describes tightening an already-approved population. No reject inference is applied.
- **`TARGET` is not a Basel default.** It marks payment difficulties on early instalments.
- **LGD is assumed, EAD is a proxy.** There are no recovery cash flows and the annuity period is not documented. All profit and ECL figures are illustrative.
- **Staging is a proxy.** `installments_payments` describes prior loans, not the loan being scored, and there is no SICR test against origination PD.
- **Constant-hazard lifetime PD and placeholder scenarios.** The multipliers are not the output of a macroeconomic model.
- **WoE leakage inside CV.** Bins fitted on all of train slightly flatter fold scores. Validation and test are the honest checks.

## Possible extensions

- Refit `woebin` inside each CV fold to remove the mild CV optimism.
- Out-of-time or vintage-based validation if dates become available.
- SHAP-guided interaction features added back into the scorecard.
- Segmented scorecards (bureau vs no bureau, new vs repeat).
- Reject inference.
- PD term structure to replace the constant hazard, and a macro-linked scenario model.
- Model monitoring: PSI, Gini and calibration tracking after deployment.

## License

Choose a licence (e.g. MIT) and add a `LICENSE` file. The Home Credit data is subject to Kaggle's competition terms and is not redistributed here.
