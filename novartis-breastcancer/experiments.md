# Experiment Log — Novartis Breast Cancer Survival Prediction

All experiments use patient-grouped, event-stratified cross-validation (`StratifiedGroupKFold`, `groups=USUBJID`, `stratify=EVENT`, `seed=42`). The 6-row test set (`X_test_final.csv`) is never used for training, tuning, or model selection.

## Summary Table

| Exp | Stage | Model & Features | CV Scheme | Mean Harrell C-index ± SD | Uno IPCW C (`τ=1460d`) | Mean TD-AUC | IBS (`30–1470d`, KM=`0.2081`) | Overfit Gap | Notes |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| E01 | Baseline | CoxPH (`L2=0.1`, base `254` post-OHE) | 5-Fold | `0.5921 ± 0.0218` | `0.5852` | `0.6223` | `0.2143` (`-2.9%` skill) | `0.1343` | Over-spread survival probs; `3/254` nominal PH flags (`0` Bonferroni) |
| E02 | Baseline | RSF (`n=200, leaf=15, sqrt`, base) | 5-Fold | `0.6052 ± 0.0261` | `0.5969` | `0.6375` | `0.2011` (`+3.4%` skill) | `0.1181` | Beats KM null; OOB `0.6079`; `8.7×` faster than CoxPH |
| E03 | Tuning | CoxPH (`L2=0.1`, base) | Rep 5×5 | `0.5964 ± 0.0273` | `0.5852` | `0.6223` | `0.2143` | `0.1299` | Best of 14 ridge CoxPH configs (`pruned L2=0.5` cut gap to `0.088`) |
| E04 | Tuning | CoxNet (`l1=0.3, α=0.1027`, pruned `161`) | Rep 5×5 | `0.6100 ± 0.0240` | `0.5977` | `0.6359` | `0.1987` (`+4.5%` skill) | **`0.0489`** | Sparse `32/161` non-zero predictors; slashed overfit gap by 63% |
| E05 | Tuning | ExtraSurvivalTrees (`leaf=20, mf=0.2, d=10`, pruned) | Rep 5×5 | `0.6111 ± 0.0211` | `0.5986` | `0.6408` | `0.1986` (`+4.5%` skill) | `0.0788` | Randomized splits improved over unpruned EST |
| E06 | Tuning | RSF (`n=300, leaf=25, mf=0.15, d=10`, pruned) | Rep 5×5 | `0.6160 ± 0.0187` | `0.6054` | `0.6511` | `0.1988` (`+4.5%` skill) | `0.0798` | `+0.0094` over baseline RSF on 5×5 CV |
| E07 | Tuning | **GBSA** (`n=120, lr=0.03, d=3, leaf=30, sub=0.7`, pruned) | Rep 5×5 | `0.6180 ± 0.0187` | `0.6080` | **`0.6593`** | **`0.1970` (`+5.3%` skill)** | `0.0693` | Best single model overall |
| E08 | Ensemble | `CoxNet+RSF+GBSA` (equal z-score) | Rep 5×5 | `0.6196 ± 0.0213` | **`0.6086`** | `0.6563` | `0.1972` (`+5.2%` skill) | — | Near-tied top ensemble |
| E09 | **Final** | **`CoxNet+RSF+EST+GBSA` (equal z-score)** | Rep 5×5 | **`0.6196 ± 0.0213`** | `0.6080` | `0.6548` | `0.1974` (`+5.2%` skill) | — | Selected final model (`ΔC=+0.0240, p=0.032` vs tuned CoxPH) |

## Key Takeaways
- **Feature pruning (`min_cat_count=10`, `min_nonmode_count=10`, `max_corr=0.95`)** improved all four `scikit-survival` model families on Repeated 5×5 CV.
- **Calibration discovery:** Weakly penalized CoxPH underperformed the Kaplan-Meier null on IBS (`0.2143` vs `0.2081`); both CoxNet and tree/boosting models beat the null cleanly (`0.1970–0.1988`).
- **Top shared predictors:** `METALOC4`, `STAGEINITDAY`, `AGEGROUP`, `CMATC_37`, and `RECSTATUS2`.
- **Test-set submission:** Saved to `artifacts/submissions/submission.csv` and verified against `data/raw/sample_submission.csv` (`6` rows, `0` NaNs, exact `USUBJID` alignment).
