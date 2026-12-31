# Novartis Breast Cancer Survival Prediction

A research-oriented, leak-free **time-to-event (survival analysis)** pipeline predicting post-Day-99 breast cancer progression-free survival (`TIME_AFTER_DAY99`, `EVENT`) across clinical trial records using **semi-parametric linear survival models**, **survival tree ensembles**, **gradient-boosted survival analysis**, and **diverse risk-standardized ensembles**.

---

## Table of Contents
- [Project Overview & Problem Statement](#project-overview--problem-statement)
- [Dataset Description](#dataset-description)
- [Project Structure](#project-structure)
- [Preprocessing & Feature Engineering](#preprocessing--feature-engineering)
- [Validation Strategy & Metrics](#validation-strategy--metrics)
- [Models Implemented & Tuning Results](#models-implemented--tuning-results)
- [Final Model Selection](#final-model-selection)
- [Key Findings & Model Interpretation](#key-findings--model-interpretation)
- [Submission Verification](#submission-verification)
- [How to Reproduce](#how-to-reproduce)
- [Dependencies](#dependencies)
- [Limitations & Future Work](#limitations--future-work)

---

## Project Overview & Problem Statement

Standard binary classification discards timing information and mishandles **right-censored** patients (individuals who have not progressed by their last follow-up). This project frames progression prediction after a **Day-99 landmark** strictly as right-censored survival analysis:

- **Target:** `(EVENT, TIME_AFTER_DAY99)` where `TIME_AFTER_DAY99 = PROGRESSDAY - 99` (strictly positive days) and `EVENT = 1` denotes observed progression, `0` denotes right-censoring.
- **Objective:** Maximize ranking discrimination (**Harrell's C-index**) while monitoring censoring-adjusted discrimination (**Uno's IPCW C-index**), **time-dependent AUC(t)**, and probability calibration (**Integrated Brier Score vs. Kaplan-Meier null**).

---

## Dataset Description

| Split | Samples | Unique Patients (`USUBJID`) | Features | Events (`1`) | Censored (`0`) | Median KM Survival (post-Day 99) | `STUDYTYPE` Composition |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Train** | `1,146` | `1,146` (`0` duplicates) | `243` | `606` (`52.9%`) | `540` (`47.1%`) | `1,009.0` days (`[1, 2416]`) | `STUDYTYPE = 2`: `1,146` (`100%`) |
| **Test** | `6` | `6` (`0` overlap w/ train) | `243` | — (unlabeled) | — | — | `STUDYTYPE = 1`: `3`, `STUDYTYPE = 2`: `3` |

> **Key Domain Insight:** All training observations belong to `STUDYTYPE = 2`, whereas `3/6` test observations belong to unseen `STUDYTYPE = 1`. Consequently, cross-study generalization to `STUDYTYPE = 1` cannot be measured from training CV alone. Additionally, `5/6` test rows have `RECSTATUS3 = 0` (only `16/1,146` = `1.4%` in training), and `1` test row has unseen `STAGEINIT = 2.0`.

---

## Project Structure

```text
novartis-breastcancer/
├── config/
│   └── experiment_config.json        # Centralized seeds, paths, CV & column settings
├── data/
│   ├── raw/                          # Read-only raw CSVs & sample_submission.csv
│   └── processed/                    # Engineered, imputed train/test CSVs (243 features)
├── src/                              # Modular, reusable survival analysis library
│   ├── config.py                     # Relative-path-safe config loader
│   ├── preprocessing.py              # Leak-free SurvivalFeaturePreprocessor
│   ├── features.py                   # Data loaders, leakage guards, matrix diagnostics
│   ├── cv.py                         # Single & Repeated StratifiedGroupKFold utilities
│   ├── metrics.py                    # Harrell C, Uno IPCW C, IBS, TD-AUC, bootstrap tests
│   ├── ensemble.py                   # Z-score & percentile-rank survival risk blending
│   └── models/
│       ├── cox.py                    # lifelines CoxPH & sksurv CoxNet wrappers
│       ├── gbm.py                    # RSF, ExtraSurvivalTrees & GBSA wrappers
│       └── nn.py                     # Rationale for omitting deep survival NNs at n=1,146
├── scripts/
│   ├── 01_eda.py                     # From 01_dataset_understanding + 02_eda
│   ├── 02_preprocess_and_fe.py       # From 03_preprocessing + 04_feature_engineering
│   ├── 03_baseline_models.py         # From 08_baseline_models (saves folds & OOF)
│   ├── 04_model_evaluation.py        # From 06_model_evaluation (reuses saved OOF)
│   ├── 05_tune_and_interpret.py      # From 09_model_tuning_and_interpretation
│   ├── 06_predict_and_submit.py      # From 07_kaggle_submit (validates submission)
│   ├── run_pipeline.py               # Master end-to-end runner (Stages 01 -> 06)
│   ├── train_baseline.py             # Compact baseline OOF reproducer
│   └── run_experiment.py             # Full Repeated 5x5 CV tuning suite
├── artifacts/
│   ├── folds.csv                     # Locked 5-fold patient-grouped assignments
│   ├── oof/                          # Persisted baseline & tuned OOF predictions / survival curves
│   ├── models/                       # Regenerated via scripts/run_experiment.py (gitignored)
│   └── submissions/
│       └── submission.csv            # Verified final submission (6 rows)
├── reports/                          # CSV metric tables & evaluation logs
│   └── figures/                      # Publication-grade PNG plots
├── experiments.md                    # Complete chronological experiment log
├── requirements.txt
└── README.md
```

---

## Preprocessing & Feature Engineering

Implemented deterministically in `scripts/02_preprocess_and_fe.py` (exact match to `data/processed/*_final.csv`, `max |diff| = 0.00e+00`):
- Constructed Day-99 landmark survival target (`TIME_AFTER_DAY99`, `EVENT`) and removed target/ID leakage columns (`PROGRESS`, `PROGRESSDAY`, `USUBJID`, `STUDYTYPE`).
- Added grouped clinical totals (`*_TOTAL`) and missingness-preserving availability flags (`*_AVAILABLE`) across 7 clinical coding families (`CMATC`, `CTCHLG`, `CTCSOC`, `MHHLG`, `MHSOC`, `SAEHLG`, `SAESOC`).
- Imputed remaining values using training-only medians/modes (zero missing cells remain in both train and test).

Added **fold-safe, inside-CV preprocessing** via `src/preprocessing.py` (`SurvivalFeaturePreprocessor`):
- Drops zero-variance (`SAEHLG_10`, `CMATC_AVAILABLE`) and exact duplicate columns (`CTCSOC_AVAILABLE`, `MHSOC_AVAILABLE`, `SAESOC_AVAILABLE`).
- One-hot encodes nominal/special-coded categorical columns (`ETHNIC` with codes `97, 98`; `HISTGRAD` with code `99`; `STAGEBSL`; `STAGEINIT`) with `drop="first", handle_unknown="ignore"`.
- **`pruned` ablation (used in tuning):** collapses rare categories (`< 10`), removes ultra-sparse indicators (`< 10` non-mode observations), and applies greedy collinearity pruning (`|r| ≥ 0.95`), reducing the post-OHE space from **`254` → `161` clean predictors**.

---

## Validation Strategy & Metrics

- **CV Scheme:** **Repeated 5×5 `StratifiedGroupKFold`** (`25` splits; stratified by `EVENT`, grouped by `USUBJID`, zero patient overlap). Every preprocessing step is fit strictly inside each training fold.
- **Primary Metric:** **Harrell's Concordance Index (C-index)** (`0.50` = random ranking, `1.00` = perfect concordance).
- **Secondary Metrics:**
  - **Uno's IPCW C-index (`τ = 1,460` days)** — corrects for censoring-distribution bias.
  - **Time-Dependent Cumulative/Dynamic `AUC(t)`** at `180, 365, 730, 1095, 1460` days.
  - **Integrated Brier Score (`IBS`, `30–1,470` days)** compared against the **Kaplan-Meier null benchmark (`0.2081`)**.
  - **Kaplan-Meier Log-Rank Tests & Paired Stratified Bootstrap (`B = 2,000`)** for statistical inference.

---

## Models Implemented & Tuning Results

Five survival model families suited to `n = 1,146` / `606` events were evaluated (deep survival NNs are intentionally excluded — see `src/models/nn.py`).

| Model | Features | Repeated 5×5 Mean C ± SD | Single-5F Uno IPCW C | Mean TD-AUC | IBS (`KM = 0.2081`) | Overfit Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Ensemble: `CoxNet+RSF+EST+GBSA` (z-score)** | pruned | **`0.6196 ± 0.0213`** | `0.6080` | `0.6548` | `0.1974` (`+5.2%`) | — |
| Ensemble: `CoxNet+RSF+GBSA` (z-score) | pruned | `0.6196 ± 0.0213` | **`0.6086`** | `0.6563` | `0.1972` (`+5.2%`) | — |
| Ensemble: `CoxNet+RSF+EST+GBSA` (rank) | pruned | `0.6185 ± 0.0209` | `0.6072` | `0.6533` | `0.1974` (`+5.2%`) | — |
| **GBSA (tuned)** | pruned | `0.6180 ± 0.0187` | `0.6080` | **`0.6593`** | **`0.1970` (`+5.3%`)** | `0.0693` |
| **RSF (tuned)** | pruned | `0.6160 ± 0.0187` | `0.6054` | `0.6511` | `0.1988` (`+4.5%`) | `0.0798` |
| **ExtraSurvivalTrees (tuned)** | pruned | `0.6111 ± 0.0211` | `0.5986` | `0.6408` | `0.1986` (`+4.5%`) | `0.0788` |
| **CoxNet (tuned, 32/161 non-zero)** | pruned | `0.6100 ± 0.0240` | `0.5977` | `0.6359` | `0.1987` (`+4.5%`) | **`0.0489`** |
| **RSF (baseline, untuned)** | base | `0.6066 ± 0.0212` | `0.5969`\* | `0.6375`\* | `0.2011` (`+3.4%`)\* | `0.1160` |
| **CoxPH (`L2 = 0.1`, baseline / best CoxPH)** | base | `0.5964 ± 0.0273` | `0.5852` | `0.6223` | `0.2143` (`-2.9%`) | `0.1299` |

*\*Single 5-fold baseline metrics reported in `reports/evaluation_model_comparison.csv`.*

---

## Final Model Selection

Selected final pipeline: **`Ensemble: CoxNet + RSF + EST + GBSA` (equal-weight z-score blend, pruned features)**
- Achieved the highest **Repeated 5×5 CV Mean Harrell's C-index (`0.6196 ± 0.0213`)** — **`+0.0232`** above baseline CoxPH and **`+0.0130`** above baseline RSF.
- **Statistically significant improvement over tuned CoxPH:** paired stratified bootstrap (`B = 2,000`, pooled OOF) **`ΔC = +0.0240`, 95% CI `[+0.0028, +0.0451]`, `p = 0.032`**.
- Strong calibration (**`IBS = 0.1974`**, `+5.2%` Brier skill vs. KM null `0.2081`) compared to weakly penalized CoxPH (`0.2143`, worse than KM null).
- Test-time component standardization uses **training-set mean and standard deviation** (never test-set statistics on `n = 6`).
- Zero learned ensemble weights prevent meta-overfitting on `n = 1,146`.

---

## Key Findings & Model Interpretation

- **Calibration discovery (via Brier Score):** Harrell's C-index alone missed that baseline CoxPH (`L2 = 0.1`) severely *over-spread* predicted survival probabilities (`IBS = 0.2143 > 0.2081`). Regularization (`CoxNet`) and pruning immediately restored calibration (`IBS = 0.1987`).
- **Proportional hazards check:** Only `3 / 254` (`1.2%`) covariates showed nominal Schoenfeld violations (`p < 0.05`) and `0` after Bonferroni correction. High-dimensional overfitting — not severe global PH violation — drove CoxPH's baseline shortfall.
- **Cross-family consensus on top predictors** (GBSA OOF permutation `ΔC` & CoxNet exact linear Shapley `|φ|`):
  1. **`METALOC4`** (GBSA `ΔC = +0.0537`; CoxNet `β = +0.1915`, `HR = 1.211`)
  2. **`STAGEINITDAY`** (GBSA `ΔC = +0.0391`; CoxNet `β = +0.0898`, `HR = 1.094`; exhibits non-linear PDP upturn near 0)
  3. **`AGEGROUP`** (GBSA `ΔC = +0.0093`; CoxNet `β = -0.0450`, `HR = 0.956`)
  4. **`CMATC_37`** (GBSA `ΔC = +0.0031`; CoxNet `β = +0.0569`)
  5. **`RECSTATUS2`** (GBSA `ΔC = +0.0016`; CoxNet `β = -0.0466`)
- *All interpretations denote statistical associations conditional on Day-99 progression-free survival — not causal claims.*

---

## Submission Verification

Final submission generated at [`artifacts/submissions/submission.csv`](artifacts/submissions/submission.csv) and verified in `scripts/06_predict_and_submit.py`:
- Exact header (`USUBJID,prediction`), `6` rows, exact ID order matching `data/raw/sample_submission.csv`, zero `NaN`/infinite values, non-constant continuous risk scores (**higher = higher progression risk / shorter expected PFS**).
- Verified to match the serialized model bundle (`artifacts/models/final_survival_model.joblib`) to `< 1e-10`.

---

## How to Reproduce

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full end-to-end Python pipeline (fast: reuses saved tuning results)
python scripts/run_pipeline.py

# Optional flags:
#   python scripts/run_pipeline.py --run-tuning       # Re-run full Repeated 5x5 CV tuning (~10 min)
#   python scripts/run_pipeline.py --write-processed  # Regenerate data/processed/*.csv from data/raw/
```

Pipeline stage order:
`01_eda.py` → `02_preprocess_and_fe.py` → `03_baseline_models.py` → `04_model_evaluation.py` → `05_tune_and_interpret.py` → `06_predict_and_submit.py`.

---

## Dependencies

See [`requirements.txt`](requirements.txt) — core stack: `numpy`, `pandas`, `scipy`, `scikit-learn`, `lifelines`, `scikit-survival`, `matplotlib`, `seaborn`, `joblib`, `nbformat`, `nbconvert`, `ipykernel`.

---

## Limitations & Future Work

1. **Unseen Study Protocol (`STUDYTYPE = 1`):** `100%` of training patients come from `STUDYTYPE = 2`; `3/6` test patients belong to `STUDYTYPE = 1`. Multi-study training data is needed to quantify and mitigate domain shift.
2. **Covariate Shift on `n = 6` Test Set:** `5/6` test patients have rare `RECSTATUS3 = 0` (`1.4%` in train), and `1` has unseen `STAGEINIT = 2.0`. Test leaderboard scores on 6 patients carry extreme variance.
3. **Nested CV & External Validation:** Tuning across 43 configs on the same Repeated 5×5 splits introduces minor selection optimism; nested CV and external cohort validation are the logical next step.
4. **Future Model Extensions:** Benchmark `XGBoost` (`survival:aft` / `survival:cox`), `LightGBM`, calibrated stacking, time-varying Cox terms for `METALOC4`/`AGEGROUP`, and `shap` TreeExplainer when available.
5. **Large Serialized Binary:** `artifacts/models/final_survival_model.joblib` (~329 MB due to RSF/EST leaf survival curves) is gitignored; regenerate reproducibly with `python scripts/run_experiment.py`.
