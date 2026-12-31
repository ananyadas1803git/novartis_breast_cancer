"""Stage 03: Baseline Survival Models (CoxPH & Random Survival Forest).

Converts notebooks/08_baseline_models.ipynb into a reproducible Python script.
Fits full-data diagnostic CoxPH (with PH assumption checks via Schoenfeld residuals)
and baseline RSF, evaluates both via leak-free 5-fold StratifiedGroupKFold, saves
folds, OOF predictions, survival curves, CSV reports, and figures.
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test, proportional_hazard_test

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.cv import make_stratified_group_splits, save_folds_csv
from src.features import audit_feature_matrix, load_training_dataset
from src.metrics import compute_harrell_cindex, evaluate_by_studytype
from src.models.cox import fit_predict_coxph
from src.models.gbm import fit_predict_rsf
from src.preprocessing import SurvivalFeaturePreprocessor


def main() -> None:
    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})

    cfg = load_config(ROOT)
    ds = load_training_dataset(cfg)
    reports_dir = cfg.path("reports_dir")
    figures_dir = cfg.path("figures_dir")
    oof_dir = cfg.path("oof_dir")
    for d in (reports_dir, figures_dir, oof_dir):
        d.mkdir(parents=True, exist_ok=True)

    diag = audit_feature_matrix(ds.X_train)
    print(f"Loaded X_train: {ds.X_train.shape} | rank={diag['matrix_rank']} | const={diag['const_cols']} | dup={diag['dup_cols']}")

    time_grid = np.arange(
        cfg.raw["evaluation"]["time_grid_start"],
        cfg.raw["evaluation"]["time_grid_stop"] + 1,
        cfg.raw["evaluation"]["time_grid_step"],
        dtype=float,
    )
    cox_cfg = cfg.raw["baseline_models"]["coxph"]
    rsf_cfg = dict(cfg.raw["baseline_models"]["rsf"])

    # 1. Full-data CoxPH diagnostic fit & PH assumption test
    p_cox_full = SurvivalFeaturePreprocessor(categorical_cols=cfg.categorical_ohe_cols, scale=True)
    X_cox_full = p_cox_full.fit_transform(ds.X_train)
    df_cox_full = X_cox_full.copy()
    df_cox_full[cfg.duration_col] = ds.y_time.to_numpy()
    df_cox_full[cfg.event_col] = ds.y_event.to_numpy()
    cph_full = CoxPHFitter(penalizer=cox_cfg["penalizer"], l1_ratio=cox_cfg["l1_ratio"])
    cph_full.fit(df_cox_full, duration_col=cfg.duration_col, event_col=cfg.event_col)
    cox_insample = compute_harrell_cindex(
        ds.y_event.to_numpy(), ds.y_time.to_numpy(), cph_full.predict_log_partial_hazard(X_cox_full).to_numpy()
    )
    ph_summary = proportional_hazard_test(cph_full, df_cox_full, time_transform="rank").summary.sort_values("p")
    print(f"Full CoxPH apparent C={cox_insample:.4f} | PH violations p<0.05: {int((ph_summary['p'] < 0.05).sum())}/{len(ph_summary)}")

    # 2. Full-data RSF baseline fit
    p_rsf_full = SurvivalFeaturePreprocessor(categorical_cols=cfg.categorical_ohe_cols, scale=False)
    X_rsf_full = p_rsf_full.fit_transform(ds.X_train)
    rsf_full, _, _ = fit_predict_rsf(
        X_rsf_full, ds.y_struct, X_rsf_full,
        params=dict(rsf_cfg, oob_score=True, n_jobs=-1, random_state=cfg.random_seed),
    )
    rsf_insample = compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), rsf_full.predict(X_rsf_full))
    print(f"Full RSF apparent C={rsf_insample:.4f} | OOB C={rsf_full.oob_score_:.4f}")

    # 3. 5-Fold StratifiedGroupKFold CV
    splits = make_stratified_group_splits(ds.X_train, ds.y_event, ds.train_ids, n_splits=cfg.n_splits, random_state=cfg.random_seed)
    save_folds_csv(ds.train_ids, splits, cfg.path("folds_file"), id_col=cfg.id_col)

    oof_cox = np.full(len(ds.X_train), np.nan)
    oof_rsf = np.full(len(ds.X_train), np.nan)
    oof_cox_surv = np.full((len(ds.X_train), len(time_grid)), np.nan)
    oof_rsf_surv = np.full((len(ds.X_train), len(time_grid)), np.nan)
    fold_rows = []

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        X_tr, X_va = ds.X_train.iloc[tr_idx], ds.X_train.iloc[va_idx]
        t_tr, t_va = ds.y_time.iloc[tr_idx].to_numpy(), ds.y_time.iloc[va_idx].to_numpy()
        e_tr, e_va = ds.y_event.iloc[tr_idx].to_numpy(), ds.y_event.iloc[va_idx].to_numpy()

        # CoxPH
        pc = SurvivalFeaturePreprocessor(categorical_cols=cfg.categorical_ohe_cols, scale=True)
        Xtr_c, Xva_c = pc.fit_transform(X_tr), pc.transform(X_va)
        t0 = time.perf_counter()
        mc, r_c, s_c = fit_predict_coxph(
            Xtr_c, t_tr, e_tr, Xva_c,
            duration_col=cfg.duration_col, event_col=cfg.event_col,
            penalizer=cox_cfg["penalizer"], l1_ratio=cox_cfg["l1_ratio"], time_grid=time_grid,
        )
        tc = time.perf_counter() - t0
        oof_cox[va_idx], oof_cox_surv[va_idx] = r_c, s_c
        c_cox_va = compute_harrell_cindex(e_va, t_va, r_c, cross_check=True)
        c_cox_tr = compute_harrell_cindex(e_tr, t_tr, mc.predict_log_partial_hazard(Xtr_c).to_numpy())

        # RSF
        pr = SurvivalFeaturePreprocessor(categorical_cols=cfg.categorical_ohe_cols, scale=False)
        Xtr_r, Xva_r = pr.fit_transform(X_tr), pr.transform(X_va)
        t0 = time.perf_counter()
        mr, r_r, s_r = fit_predict_rsf(
            Xtr_r, ds.y_struct[tr_idx], Xva_r,
            params=dict(rsf_cfg, n_jobs=-1, random_state=cfg.random_seed + fold), time_grid=time_grid,
        )
        tr_sec = time.perf_counter() - t0
        oof_rsf[va_idx], oof_rsf_surv[va_idx] = r_r, s_r
        c_rsf_va = compute_harrell_cindex(e_va, t_va, r_r, cross_check=True)
        c_rsf_tr = compute_harrell_cindex(e_tr, t_tr, mr.predict(Xtr_r))

        fold_rows.append({
            "Fold": fold, "Train_N": len(tr_idx), "Val_N": len(va_idx), "Val_Events": int(e_va.sum()),
            "Val_Event_Rate": float(e_va.mean()),
            "CoxPH_Train_C": c_cox_tr, "CoxPH_Val_C": c_cox_va, "CoxPH_Features": Xtr_c.shape[1], "CoxPH_Fit_Sec": tc,
            "RSF_Train_C": c_rsf_tr, "RSF_Val_C": c_rsf_va, "RSF_Features": Xtr_r.shape[1], "RSF_Fit_Sec": tr_sec,
        })
        print(f"Fold {fold}: CoxPH C={c_cox_va:.4f} | RSF C={c_rsf_va:.4f}")

    folds_df = pd.DataFrame(fold_rows)
    cox_oof_c = compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), oof_cox)
    rsf_oof_c = compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), oof_rsf)

    # Save OOF artifacts
    pd.DataFrame({cfg.id_col: ds.train_ids, "cox_oof_risk": oof_cox, "rsf_oof_risk": oof_rsf}).to_csv(
        oof_dir / "baseline_oof_predictions.csv", index=False
    )
    tcols = [f"t_{int(t)}" for t in time_grid]
    pd.DataFrame(oof_cox_surv, index=ds.train_ids, columns=tcols).to_csv(oof_dir / "baseline_cox_oof_survival.csv")
    pd.DataFrame(oof_rsf_surv, index=ds.train_ids, columns=tcols).to_csv(oof_dir / "baseline_rsf_oof_survival.csv")

    # Save baseline CSV tables
    results_df = pd.DataFrame([
        {
            "Scope": "Overall_5Fold_CV", "STUDYTYPE": "ALL_TRAIN (2)", "Model": "Random Survival Forest",
            "Library": "scikit-survival", "N_Folds": cfg.n_splits,
            "CV_Mean_C_Index": folds_df["RSF_Val_C"].mean(), "CV_Std_C_Index": folds_df["RSF_Val_C"].std(ddof=1),
            "CV_Min_C_Index": folds_df["RSF_Val_C"].min(), "CV_Max_C_Index": folds_df["RSF_Val_C"].max(),
            "Pooled_OOF_C_Index": rsf_oof_c, "Mean_Train_C_Index": folds_df["RSF_Train_C"].mean(),
            "Full_Apparent_C_Index": rsf_insample,
            "Overfit_Gap": folds_df["RSF_Train_C"].mean() - folds_df["RSF_Val_C"].mean(),
            "Mean_Fit_Sec": folds_df["RSF_Fit_Sec"].mean(), "N_Samples": len(ds.X_train), "N_Events": int(ds.y_event.sum()),
        },
        {
            "Scope": "Overall_5Fold_CV", "STUDYTYPE": "ALL_TRAIN (2)", "Model": "CoxPH (L2=0.1)",
            "Library": "lifelines", "N_Folds": cfg.n_splits,
            "CV_Mean_C_Index": folds_df["CoxPH_Val_C"].mean(), "CV_Std_C_Index": folds_df["CoxPH_Val_C"].std(ddof=1),
            "CV_Min_C_Index": folds_df["CoxPH_Val_C"].min(), "CV_Max_C_Index": folds_df["CoxPH_Val_C"].max(),
            "Pooled_OOF_C_Index": cox_oof_c, "Mean_Train_C_Index": folds_df["CoxPH_Train_C"].mean(),
            "Full_Apparent_C_Index": cox_insample,
            "Overfit_Gap": folds_df["CoxPH_Train_C"].mean() - folds_df["CoxPH_Val_C"].mean(),
            "Mean_Fit_Sec": folds_df["CoxPH_Fit_Sec"].mean(), "N_Samples": len(ds.X_train), "N_Events": int(ds.y_event.sum()),
        },
    ])
    results_df.to_csv(reports_dir / "baseline_results.csv", index=False)
    folds_df.to_csv(reports_dir / "baseline_cv_folds.csv", index=False)

    sw_df = evaluate_by_studytype(
        ds.train_studytype, ds.y_event.to_numpy(), ds.y_time.to_numpy(),
        {"CoxPH (L2=0.1)": oof_cox, "Random Survival Forest": oof_rsf},
        expected_studies=sorted(ds.test_studytype.unique().tolist()),
    )
    sw_df.to_csv(reports_dir / "baseline_studywise_results.csv", index=False)

    # Save key CoxPH hazard ratio figure
    top20 = cph_full.summary.assign(abs_c=lambda d: d["coef"].abs()).sort_values("abs_c", ascending=False).head(20).sort_values("coef")
    fig, ax = plt.subplots(figsize=(9.5, 7.2))
    yp = np.arange(len(top20))
    cols = ["#C44E52" if p < 0.05 else "#7F8C8D" for p in top20["p"]]
    ax.errorbar(top20["coef"], yp, xerr=[top20["coef"] - top20["coef lower 95%"], top20["coef upper 95%"] - top20["coef"]], fmt="none", ecolor="gray", capsize=3)
    ax.scatter(top20["coef"], yp, c=cols, s=50, zorder=3)
    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_yticks(yp)
    ax.set_yticklabels(top20.index, fontsize=9)
    ax.set_xlabel("Log Hazard Ratio per 1-SD (95% CI)")
    ax.set_title("CoxPH Baseline: Top 20 Covariates by |Log Hazard Ratio|")
    plt.tight_layout()
    plt.savefig(figures_dir / "coxph_hazard_ratios.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Baseline results saved to {reports_dir / 'baseline_results.csv'}")
    print(f"CoxPH Mean C={folds_df['CoxPH_Val_C'].mean():.4f} ± {folds_df['CoxPH_Val_C'].std(ddof=1):.4f} | RSF Mean C={folds_df['RSF_Val_C'].mean():.4f} ± {folds_df['RSF_Val_C'].std(ddof=1):.4f}")


if __name__ == "__main__":
    main()
