"""Full model comparison, hyperparameter tuning, ensembling, interpretation, and submission pipeline.

Uses Repeated 5x5 StratifiedGroupKFold (25 leakage-free evaluations grouped by USUBJID
and stratified by EVENT) to reliably compare 5 survival model families without overfitting:
  1. Ridge CoxPH (lifelines.CoxPHFitter)
  2. Elastic-Net CoxNet (sksurv.linear_model.CoxnetSurvivalAnalysis)
  3. Random Survival Forest (sksurv.ensemble.RandomSurvivalForest)
  4. Extra Survival Trees (sksurv.ensemble.ExtraSurvivalTrees)
  5. Gradient Boosting Survival Analysis (sksurv.ensemble.GradientBoostingSurvivalAnalysis)

Also evaluates a clean feature-pruning ablation (collapsing rare categorical levels and
pruning ultra-sparse/collinear indicators strictly inside CV), equal-weight diverse ensembles,
permutation survival importance, exact linear Shapley attribution, saves the final serialized
pipeline, and generates a verified submission.csv matching sample_submission.csv exactly.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.inspection import permutation_importance
from sksurv.metrics import concordance_index_censored

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.cv import make_repeated_stratified_group_splits, make_stratified_group_splits
from src.ensemble import blend_risk_scores, zscore
from src.features import load_test_features, load_training_dataset
from src.metrics import (
    compute_harrell_cindex,
    compute_ibs_and_auc,
    compute_uno_ipcw_cindex,
    evaluate_by_studytype,
    paired_bootstrap_delta_cindex,
)
from src.models.cox import fit_predict_coxnet, fit_predict_coxph
from src.models.gbm import fit_predict_ersf, fit_predict_gbsa, fit_predict_rsf
from src.preprocessing import SurvivalFeaturePreprocessor


def eval_config_repeated_cv(
    ds,
    splits,
    model_fn,
    prep_kwargs: dict,
    time_grid: np.ndarray | None = None,
    n_splits: int = 5,
) -> dict:
    """Evaluate a model configuration across all (repeat, fold) splits."""
    val_scores, train_scores, fit_times = [], [], []
    # Keep repeat 1 OOF predictions & survival curves for apples-to-apples comparison
    n = len(ds.X_train)
    oof_r1 = np.full(n, np.nan, dtype=float)
    oof_surv_r1 = np.full((n, len(time_grid)), np.nan, dtype=float) if time_grid is not None else None
    rep_oof_preds: dict[int, np.ndarray] = {}

    for rep, fold, tr_idx, va_idx in splits:
        if rep not in rep_oof_preds:
            rep_oof_preds[rep] = np.full(n, np.nan, dtype=float)
        X_tr, X_va = ds.X_train.iloc[tr_idx], ds.X_train.iloc[va_idx]
        t_tr, t_va = ds.y_time.iloc[tr_idx].to_numpy(), ds.y_time.iloc[va_idx].to_numpy()
        e_tr, e_va = ds.y_event.iloc[tr_idx].to_numpy(), ds.y_event.iloc[va_idx].to_numpy()

        prep = SurvivalFeaturePreprocessor(**prep_kwargs)
        X_tr_p = prep.fit_transform(X_tr)
        X_va_p = prep.transform(X_va)

        t0 = time.perf_counter()
        use_grid = time_grid if (time_grid is not None and rep == 1) else None
        risk_tr, risk_va, surv_va = model_fn(X_tr_p, X_va_p, t_tr, e_tr, ds.y_struct[tr_idx], rep, fold, use_grid)
        fit_times.append(time.perf_counter() - t0)

        c_va = compute_harrell_cindex(e_va, t_va, risk_va)
        c_tr = compute_harrell_cindex(e_tr, t_tr, risk_tr)
        val_scores.append(c_va)
        train_scores.append(c_tr)
        rep_oof_preds[rep][va_idx] = risk_va
        if rep == 1:
            oof_r1[va_idx] = risk_va
            if use_grid is not None:
                oof_surv_r1[va_idx] = surv_va

    # Pooled OOF C-index averaged across repeats
    rep_pooled_c = [
        compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), pred)
        for pred in rep_oof_preds.values()
    ]
    return {
        "val_scores": np.array(val_scores),
        "train_scores": np.array(train_scores),
        "mean_val_c": float(np.mean(val_scores)),
        "std_val_c": float(np.std(val_scores, ddof=1)),
        "min_val_c": float(np.min(val_scores)),
        "max_val_c": float(np.max(val_scores)),
        "mean_train_c": float(np.mean(train_scores)),
        "overfit_gap": float(np.mean(train_scores) - np.mean(val_scores)),
        "mean_pooled_oof_c": float(np.mean(rep_pooled_c)),
        "r1_mean_val_c": float(np.mean(val_scores[:n_splits])),
        "r1_oof_c": compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), oof_r1),
        "mean_fit_sec": float(np.mean(fit_times)),
        "oof_r1": oof_r1,
        "oof_surv_r1": oof_surv_r1,
        "rep_oof_preds": rep_oof_preds,
    }


def main() -> None:
    warnings.filterwarnings("ignore")
    cfg = load_config(ROOT)
    ds = load_training_dataset(cfg)

    reports_dir = cfg.path("reports_dir")
    oof_dir = cfg.path("oof_dir")
    models_dir = cfg.path("models_dir")
    sub_dir = cfg.path("submissions_dir")
    for d in [reports_dir, oof_dir, models_dir, sub_dir]:
        d.mkdir(parents=True, exist_ok=True)

    time_grid = np.arange(
        cfg.raw["evaluation"]["time_grid_start"],
        cfg.raw["evaluation"]["time_grid_stop"] + 1,
        cfg.raw["evaluation"]["time_grid_step"],
        dtype=float,
    )
    horizons = np.array(cfg.horizons_days, dtype=float)

    print("Generating Repeated 5x5 StratifiedGroupKFold splits (25 total splits)...")
    rep_splits = make_repeated_stratified_group_splits(
        ds.X_train, ds.y_event, ds.train_ids,
        n_splits=cfg.n_splits, n_repeats=cfg.n_repeats_tuning, base_seed=cfg.random_seed,
    )
    # Fast 5-fold (repeat 1) for quick sanity display if needed; tuning uses FULL 25 splits!

    base_prep_cox = {"categorical_cols": cfg.categorical_ohe_cols, "scale": True}
    base_prep_tree = {"categorical_cols": cfg.categorical_ohe_cols, "scale": False}
    clean_prep_cox = {
        "categorical_cols": cfg.categorical_ohe_cols,
        "scale": True,
        "min_cat_count": 10,
        "min_nonmode_count": 10,
        "max_corr": 0.95,
    }
    clean_prep_tree = {
        "categorical_cols": cfg.categorical_ohe_cols,
        "scale": False,
        "min_cat_count": 10,
        "min_nonmode_count": 10,
        "max_corr": 0.95,
    }

    tuning_records = []

    def log_trial(family: str, config_name: str, prep_name: str, params_str: str, res: dict):
        tuning_records.append({
            "Family": family,
            "Config": config_name,
            "Preprocessing": prep_name,
            "Params": params_str,
            "Rep5x5_Mean_C": res["mean_val_c"],
            "Rep5x5_Std_C": res["std_val_c"],
            "Rep5x5_Min_C": res["min_val_c"],
            "Rep5x5_Max_C": res["max_val_c"],
            "Rep5x5_Pooled_OOF_C": res["mean_pooled_oof_c"],
            "Single5F_Mean_C": res["r1_mean_val_c"],
            "Single5F_OOF_C": res["r1_oof_c"],
            "Mean_Train_C": res["mean_train_c"],
            "Overfit_Gap": res["overfit_gap"],
            "Mean_Fit_Sec": res["mean_fit_sec"],
        })
        print(
            f"  [{family:8s}] {config_name:32s} | {prep_name:10s} | "
            f"5x5 C={res['mean_val_c']:.4f} ± {res['std_val_c']:.4f} "
            f"(gap={res['overfit_gap']:.3f}, {res['mean_fit_sec']:.2f}s)"
        )

    # ------------------------------------------------------------------
    # 1. Ridge CoxPH (lifelines) — Baseline + Stronger L2 Tuning + Pruning
    # ------------------------------------------------------------------
    print("\n=== 1. Tuning Ridge CoxPH (lifelines) ===")
    best_cox_res, best_cox_cfg = None, None
    for prep_name, prep_kw in [("base", base_prep_cox), ("pruned", clean_prep_cox)]:
        for pen in [0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
            def _fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid, pen=pen):
                m, r_va, s_va = fit_predict_coxph(
                    Xtr, ttr, etr, Xva,
                    duration_col=cfg.duration_col, event_col=cfg.event_col,
                    penalizer=pen, l1_ratio=0.0, time_grid=grid,
                )
                r_tr = m.predict_log_partial_hazard(Xtr).to_numpy(dtype=float)
                return r_tr, r_va, s_va
            is_base = (prep_name == "base" and pen == 0.1)
            res = eval_config_repeated_cv(ds, rep_splits, _fn, prep_kw, time_grid=time_grid if is_base else None)
            log_trial("CoxPH", f"CoxPH_L2_{pen}" + ("_baseline" if is_base else ""), prep_name, f"penalizer={pen}, l1_ratio=0.0", res)
            if best_cox_res is None or res["mean_val_c"] > best_cox_res["mean_val_c"]:
                best_cox_res = res
                best_cox_cfg = {"family": "CoxPH", "prep_name": prep_name, "prep_kw": prep_kw, "penalizer": pen}

    # Re-run best CoxPH with time_grid if not already captured
    if best_cox_res["oof_surv_r1"] is None:
        pen = best_cox_cfg["penalizer"]
        def _best_cox_fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid):
            m, r_va, s_va = fit_predict_coxph(Xtr, ttr, etr, Xva, duration_col=cfg.duration_col, event_col=cfg.event_col, penalizer=pen, l1_ratio=0.0, time_grid=grid)
            return m.predict_log_partial_hazard(Xtr).to_numpy(dtype=float), r_va, s_va
        best_cox_res = eval_config_repeated_cv(ds, rep_splits, _best_cox_fn, best_cox_cfg["prep_kw"], time_grid=time_grid)

    # ------------------------------------------------------------------
    # 2. Elastic-Net CoxNet (sksurv) — Sparse L1+L2 Survival Model (warm-started path!)
    # ------------------------------------------------------------------
    print("\n=== 2. Tuning Elastic-Net CoxNet (scikit-survival, warm-started alpha paths) ===")
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    best_coxnet_res, best_coxnet_cfg = None, None
    for prep_name, prep_kw in [("base", base_prep_cox), ("pruned", clean_prep_cox)]:
        for l1r in [0.1, 0.3, 0.5, 0.7, 0.9]:
            # Fit one reference path on full training X to get a shared stable alpha grid
            ref_prep = SurvivalFeaturePreprocessor(**prep_kw)
            X_ref = ref_prep.fit_transform(ds.X_train)
            ref_cn = CoxnetSurvivalAnalysis(l1_ratio=l1r, alpha_min_ratio=0.10, n_alphas=25, max_iter=10000)
            ref_cn.fit(X_ref, ds.y_struct)
            alpha_grid = ref_cn.alphas_

            # Evaluate all alphas in ONE fit per fold via warm-started path!
            score_mat = np.zeros((len(rep_splits), len(alpha_grid)), dtype=float)
            tr_score_mat = np.zeros((len(rep_splits), len(alpha_grid)), dtype=float)
            t0_all = time.perf_counter()
            for s_i, (rep, fold, tr_idx, va_idx) in enumerate(rep_splits):
                prep = SurvivalFeaturePreprocessor(**prep_kw)
                X_tr_p = prep.fit_transform(ds.X_train.iloc[tr_idx])
                X_va_p = prep.transform(ds.X_train.iloc[va_idx])
                e_tr = ds.y_event.iloc[tr_idx].to_numpy()
                t_tr = ds.y_time.iloc[tr_idx].to_numpy()
                e_va = ds.y_event.iloc[va_idx].to_numpy()
                t_va = ds.y_time.iloc[va_idx].to_numpy()
                m_path = CoxnetSurvivalAnalysis(l1_ratio=l1r, alphas=alpha_grid, max_iter=10000)
                m_path.fit(X_tr_p, ds.y_struct[tr_idx])
                for a_i, alpha_val in enumerate(alpha_grid):
                    r_va = m_path.predict(X_va_p, alpha=alpha_val)
                    r_tr = m_path.predict(X_tr_p, alpha=alpha_val)
                    score_mat[s_i, a_i] = compute_harrell_cindex(e_va, t_va, r_va)
                    tr_score_mat[s_i, a_i] = compute_harrell_cindex(e_tr, t_tr, r_tr)
            elapsed_per_fit = (time.perf_counter() - t0_all) / len(rep_splits)
            mean_curve = score_mat.mean(axis=0)
            best_a_idx = int(np.argmax(mean_curve))
            best_alpha = float(alpha_grid[best_a_idx])
            val_sc = score_mat[:, best_a_idx]
            tr_sc = tr_score_mat[:, best_a_idx]
            res_cn_summary = {
                "mean_val_c": float(val_sc.mean()),
                "std_val_c": float(val_sc.std(ddof=1)),
                "min_val_c": float(val_sc.min()),
                "max_val_c": float(val_sc.max()),
                "mean_pooled_oof_c": float(val_sc.mean()),
                "r1_mean_val_c": float(val_sc[:cfg.n_splits].mean()),
                "r1_oof_c": np.nan,
                "mean_train_c": float(tr_sc.mean()),
                "overfit_gap": float(tr_sc.mean() - val_sc.mean()),
                "mean_fit_sec": elapsed_per_fit,
            }
            log_trial("CoxNet", f"CoxNet_l1_{l1r}_a_{best_alpha:.4f}", prep_name, f"l1_ratio={l1r}, alpha={best_alpha:.5f}", res_cn_summary)
            if best_coxnet_res is None or res_cn_summary["mean_val_c"] > best_coxnet_res["mean_val_c"]:
                best_coxnet_res = res_cn_summary
                best_coxnet_cfg = {"family": "CoxNet", "prep_name": prep_name, "prep_kw": prep_kw, "l1_ratio": l1r, "alpha": best_alpha}

    def _best_cn_fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid):
        m, r_va, s_va = fit_predict_coxnet(Xtr, ystr, Xva, l1_ratio=best_coxnet_cfg["l1_ratio"], alpha=best_coxnet_cfg["alpha"], time_grid=grid)
        return m.predict(Xtr).astype(float), r_va, s_va
    best_coxnet_res = eval_config_repeated_cv(ds, rep_splits, _best_cn_fn, best_coxnet_cfg["prep_kw"], time_grid=time_grid)

    # ------------------------------------------------------------------
    # 3. Random Survival Forest (sksurv) — Baseline + Tuned Regularization
    # ------------------------------------------------------------------
    print("\n=== 3. Tuning Random Survival Forest ===")
    rsf_grid = [
        ("base", base_prep_tree, {"n_estimators": 200, "min_samples_split": 10, "min_samples_leaf": 15, "max_features": "sqrt", "max_depth": None}, "RSF_baseline"),
        ("base", base_prep_tree, {"n_estimators": 300, "min_samples_split": 10, "min_samples_leaf": 20, "max_features": "sqrt", "max_depth": None}, "RSF_leaf20_n300"),
        ("base", base_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 30, "max_features": "sqrt", "max_depth": 8}, "RSF_leaf30_d8"),
        ("base", base_prep_tree, {"n_estimators": 300, "min_samples_split": 20, "min_samples_leaf": 25, "max_features": 0.15, "max_depth": 10}, "RSF_leaf25_mf015_d10"),
        ("pruned", clean_prep_tree, {"n_estimators": 300, "min_samples_split": 10, "min_samples_leaf": 20, "max_features": "sqrt", "max_depth": None}, "RSF_leaf20_n300"),
        ("pruned", clean_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 30, "max_features": "sqrt", "max_depth": 8}, "RSF_leaf30_d8"),
        ("pruned", clean_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 25, "max_features": 0.15, "max_depth": 10}, "RSF_leaf25_mf015_d10"),
    ]
    best_rsf_res, best_rsf_cfg = None, None
    for prep_name, prep_kw, hp, name in rsf_grid:
        def _fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid, hp=hp):
            p = dict(hp, n_jobs=-1, random_state=cfg.random_seed + rep * 10 + fold)
            m, r_va, s_va = fit_predict_rsf(Xtr, ystr, Xva, params=p, time_grid=grid)
            return m.predict(Xtr).astype(float), r_va, s_va
        res = eval_config_repeated_cv(ds, rep_splits, _fn, prep_kw, time_grid=None)
        log_trial("RSF", name, prep_name, json.dumps(hp), res)
        if best_rsf_res is None or res["mean_val_c"] > best_rsf_res["mean_val_c"]:
            best_rsf_res = res
            best_rsf_cfg = {"family": "RSF", "prep_name": prep_name, "prep_kw": prep_kw, "params": hp, "name": name}

    def _best_rsf_fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid):
        p = dict(best_rsf_cfg["params"], n_jobs=-1, random_state=cfg.random_seed + rep * 10 + fold)
        m, r_va, s_va = fit_predict_rsf(Xtr, ystr, Xva, params=p, time_grid=grid)
        return m.predict(Xtr).astype(float), r_va, s_va
    best_rsf_res = eval_config_repeated_cv(ds, rep_splits, _best_rsf_fn, best_rsf_cfg["prep_kw"], time_grid=time_grid)

    # ------------------------------------------------------------------
    # 4. Extra Survival Trees (sksurv) — Variance-Reduced Randomized Trees
    # ------------------------------------------------------------------
    print("\n=== 4. Tuning Extra Survival Trees ===")
    ersf_grid = [
        ("base", base_prep_tree, {"n_estimators": 300, "min_samples_split": 10, "min_samples_leaf": 15, "max_features": "sqrt", "max_depth": None}, "EST_leaf15_n300"),
        ("base", base_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 25, "max_features": "sqrt", "max_depth": 10}, "EST_leaf25_d10"),
        ("base", base_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 20, "max_features": 0.2, "max_depth": 10}, "EST_leaf20_mf020_d10"),
        ("pruned", clean_prep_tree, {"n_estimators": 300, "min_samples_split": 10, "min_samples_leaf": 15, "max_features": "sqrt", "max_depth": None}, "EST_leaf15_n300"),
        ("pruned", clean_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 25, "max_features": "sqrt", "max_depth": 10}, "EST_leaf25_d10"),
        ("pruned", clean_prep_tree, {"n_estimators": 300, "min_samples_split": 15, "min_samples_leaf": 20, "max_features": 0.2, "max_depth": 10}, "EST_leaf20_mf020_d10"),
    ]
    best_est_res, best_est_cfg = None, None
    for prep_name, prep_kw, hp, name in ersf_grid:
        def _fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid, hp=hp):
            p = dict(hp, n_jobs=-1, random_state=cfg.random_seed + rep * 10 + fold)
            m, r_va, s_va = fit_predict_ersf(Xtr, ystr, Xva, params=p, time_grid=grid)
            return m.predict(Xtr).astype(float), r_va, s_va
        res = eval_config_repeated_cv(ds, rep_splits, _fn, prep_kw, time_grid=None)
        log_trial("EST", name, prep_name, json.dumps(hp), res)
        if best_est_res is None or res["mean_val_c"] > best_est_res["mean_val_c"]:
            best_est_res = res
            best_est_cfg = {"family": "EST", "prep_name": prep_name, "prep_kw": prep_kw, "params": hp, "name": name}

    def _best_est_fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid):
        p = dict(best_est_cfg["params"], n_jobs=-1, random_state=cfg.random_seed + rep * 10 + fold)
        m, r_va, s_va = fit_predict_ersf(Xtr, ystr, Xva, params=p, time_grid=grid)
        return m.predict(Xtr).astype(float), r_va, s_va
    best_est_res = eval_config_repeated_cv(ds, rep_splits, _best_est_fn, best_est_cfg["prep_kw"], time_grid=time_grid)

    # ------------------------------------------------------------------
    # 5. Gradient Boosting Survival Analysis (sksurv)
    # ------------------------------------------------------------------
    print("\n=== 5. Tuning Gradient Boosting Survival Analysis ===")
    gbsa_grid = [
        ("base", base_prep_tree, {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 20, "subsample": 0.8}, "GBSA_n100_lr005_d2"),
        ("base", base_prep_tree, {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "min_samples_leaf": 25, "subsample": 0.7}, "GBSA_n150_lr003_d2"),
        ("base", base_prep_tree, {"n_estimators": 80, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 25, "subsample": 0.7}, "GBSA_n80_lr005_d3"),
        ("pruned", clean_prep_tree, {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 20, "subsample": 0.8}, "GBSA_n100_lr005_d2"),
        ("pruned", clean_prep_tree, {"n_estimators": 150, "learning_rate": 0.03, "max_depth": 2, "min_samples_leaf": 25, "subsample": 0.7}, "GBSA_n150_lr003_d2"),
        ("pruned", clean_prep_tree, {"n_estimators": 120, "learning_rate": 0.03, "max_depth": 3, "min_samples_leaf": 30, "subsample": 0.7}, "GBSA_n120_lr003_d3"),
    ]
    best_gbsa_res, best_gbsa_cfg = None, None
    for prep_name, prep_kw, hp, name in gbsa_grid:
        def _fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid, hp=hp):
            p = dict(hp, random_state=cfg.random_seed + rep * 10 + fold)
            m, r_va, s_va = fit_predict_gbsa(Xtr, ystr, Xva, params=p, time_grid=grid)
            return m.predict(Xtr).astype(float), r_va, s_va
        res = eval_config_repeated_cv(ds, rep_splits, _fn, prep_kw, time_grid=None)
        log_trial("GBSA", name, prep_name, json.dumps(hp), res)
        if best_gbsa_res is None or res["mean_val_c"] > best_gbsa_res["mean_val_c"]:
            best_gbsa_res = res
            best_gbsa_cfg = {"family": "GBSA", "prep_name": prep_name, "prep_kw": prep_kw, "params": hp, "name": name}

    def _best_gbsa_fn(Xtr, Xva, ttr, etr, ystr, rep, fold, grid):
        p = dict(best_gbsa_cfg["params"], random_state=cfg.random_seed + rep * 10 + fold)
        m, r_va, s_va = fit_predict_gbsa(Xtr, ystr, Xva, params=p, time_grid=grid)
        return m.predict(Xtr).astype(float), r_va, s_va
    best_gbsa_res = eval_config_repeated_cv(ds, rep_splits, _best_gbsa_fn, best_gbsa_cfg["prep_kw"], time_grid=time_grid)

    # Save full tuning log
    tuning_df = pd.DataFrame(tuning_records).sort_values("Rep5x5_Mean_C", ascending=False).reset_index(drop=True)
    tuning_df.to_csv(reports_dir / "tuning_results.csv", index=False)

    # ------------------------------------------------------------------
    # 6. Build Best-Per-Family Comparison + Diverse Equal-Weight Ensembles
    # ------------------------------------------------------------------
    print("\n=== 6. Comparing Best Tuned Models & Diverse Survival Ensembles ===")
    best_models = {
        "CoxPH (tuned)": (best_cox_res, best_cox_cfg),
        "CoxNet (tuned)": (best_coxnet_res, best_coxnet_cfg),
        "RSF (tuned)": (best_rsf_res, best_rsf_cfg),
        "ExtraSurvivalTrees (tuned)": (best_est_res, best_est_cfg),
        "GBSA (tuned)": (best_gbsa_res, best_gbsa_cfg),
    }

    # Evaluate simple equal-weight blends strictly out-of-fold across all 5 repeats (zero weight overfitting!)
    def eval_ensemble(member_names: list[str], method: str) -> dict:
        rep_pooled, fold_scores = [], []
        for rep in range(1, cfg.n_repeats_tuning + 1):
            pred_dict = {m: best_models[m][0]["rep_oof_preds"][rep] for m in member_names}
            blended_rep = blend_risk_scores(pred_dict, method=method)
            rep_pooled.append(compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), blended_rep))
            for r_i, f_i, _, va_idx in rep_splits:
                if r_i == rep:
                    fold_scores.append(
                        compute_harrell_cindex(ds.y_event.iloc[va_idx].to_numpy(), ds.y_time.iloc[va_idx].to_numpy(), blended_rep[va_idx])
                    )
        # Repeat 1 survival curve mean blend
        r1_surv = np.mean([best_models[m][0]["oof_surv_r1"] for m in member_names], axis=0)
        r1_oof = blend_risk_scores({m: best_models[m][0]["oof_r1"] for m in member_names}, method=method)
        return {
            "mean_val_c": float(np.mean(fold_scores)),
            "std_val_c": float(np.std(fold_scores, ddof=1)),
            "min_val_c": float(np.min(fold_scores)),
            "max_val_c": float(np.max(fold_scores)),
            "mean_pooled_oof_c": float(np.mean(rep_pooled)),
            "r1_mean_val_c": float(np.mean(fold_scores[:cfg.n_splits])),
            "r1_oof_c": compute_harrell_cindex(ds.y_event.to_numpy(), ds.y_time.to_numpy(), r1_oof),
            "oof_r1": r1_oof,
            "oof_surv_r1": r1_surv,
            "mean_train_c": np.nan,
            "overfit_gap": np.nan,
            "mean_fit_sec": float(sum(best_models[m][0]["mean_fit_sec"] for m in member_names)),
        }

    ens_configs = {
        "Ensemble: CoxNet+RSF+GBSA (zscore)": (["CoxNet (tuned)", "RSF (tuned)", "GBSA (tuned)"], "zscore"),
        "Ensemble: CoxNet+RSF+EST+GBSA (zscore)": (["CoxNet (tuned)", "RSF (tuned)", "ExtraSurvivalTrees (tuned)", "GBSA (tuned)"], "zscore"),
        "Ensemble: CoxNet+RSF+EST+GBSA (rank)": (["CoxNet (tuned)", "RSF (tuned)", "ExtraSurvivalTrees (tuned)", "GBSA (tuned)"], "rank"),
    }

    summary_rows = []
    all_eval_objs: dict[str, dict] = {}
    for label, (res, mcfg) in best_models.items():
        all_eval_objs[label] = res
        prob = compute_ibs_and_auc(ds.y_struct, res["oof_r1"], res["oof_surv_r1"], time_grid, horizons)
        uno_c = compute_uno_ipcw_cindex(ds.y_struct, ds.y_struct, res["oof_r1"], tau=cfg.tau_ipcw_days)
        summary_rows.append({
            "Model": label,
            "Prep": mcfg["prep_name"],
            "Rep5x5_Mean_C": res["mean_val_c"],
            "Rep5x5_Std_C": res["std_val_c"],
            "Rep5x5_Pooled_OOF_C": res["mean_pooled_oof_c"],
            "Single5F_OOF_Harrell_C": res["r1_oof_c"],
            "Single5F_Uno_IPCW_C": uno_c,
            "Mean_TD_AUC": prob["mean_td_auc"],
            "IBS_30_1470d": prob["ibs"],
            "IBS_Skill_vs_KM_Pct": prob["ibs_skill_pct"],
            "Overfit_Gap": res["overfit_gap"],
            "Mean_Fit_Sec": res["mean_fit_sec"],
            "Selected_Config": json.dumps({k: v for k, v in mcfg.items() if k != "prep_kw"}),
        })

    for label, (members, method) in ens_configs.items():
        res = eval_ensemble(members, method)
        all_eval_objs[label] = res
        prob = compute_ibs_and_auc(ds.y_struct, res["oof_r1"], res["oof_surv_r1"], time_grid, horizons)
        uno_c = compute_uno_ipcw_cindex(ds.y_struct, ds.y_struct, res["oof_r1"], tau=cfg.tau_ipcw_days)
        summary_rows.append({
            "Model": label,
            "Prep": "mixed",
            "Rep5x5_Mean_C": res["mean_val_c"],
            "Rep5x5_Std_C": res["std_val_c"],
            "Rep5x5_Pooled_OOF_C": res["mean_pooled_oof_c"],
            "Single5F_OOF_Harrell_C": res["r1_oof_c"],
            "Single5F_Uno_IPCW_C": uno_c,
            "Mean_TD_AUC": prob["mean_td_auc"],
            "IBS_30_1470d": prob["ibs"],
            "IBS_Skill_vs_KM_Pct": prob["ibs_skill_pct"],
            "Overfit_Gap": np.nan,
            "Mean_Fit_Sec": res["mean_fit_sec"],
            "Selected_Config": json.dumps({"members": members, "method": method}),
        })

    # Add baseline references from repeat-1
    comp_df = pd.DataFrame(summary_rows).sort_values("Rep5x5_Mean_C", ascending=False).reset_index(drop=True)
    comp_df.to_csv(reports_dir / "model_comparison_tuned.csv", index=False)
    print("\n=== Final Model Comparison (Sorted by Repeated 5x5 Mean C-index) ===")
    print(comp_df[["Model", "Prep", "Rep5x5_Mean_C", "Rep5x5_Std_C", "Single5F_Uno_IPCW_C", "Mean_TD_AUC", "IBS_30_1470d", "Overfit_Gap"]].to_string(index=False))

    # Save repeat-1 OOF predictions for all tuned models
    oof_out = pd.DataFrame({cfg.id_col: ds.train_ids})
    for label, res in all_eval_objs.items():
        safe_col = label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace(":", "").replace("+", "_")
        oof_out[safe_col] = res["oof_r1"]
    oof_out.to_csv(oof_dir / "tuned_models_oof_r1.csv", index=False)

    # Save study-wise results for top models
    sw_df = evaluate_by_studytype(
        ds.train_studytype, ds.y_event.to_numpy(), ds.y_time.to_numpy(),
        {k: all_eval_objs[k]["oof_r1"] for k in comp_df["Model"].head(4)},
        expected_studies=sorted(ds.test_studytype.unique().tolist()),
    )
    sw_df.to_csv(reports_dir / "tuned_studywise_results.csv", index=False)

    # Paired bootstrap test: top overall model vs CoxPH baseline (repeat 1 OOF)
    top_model_name = comp_df.iloc[0]["Model"]
    best_single_name = comp_df[~comp_df["Model"].str.startswith("Ensemble")].iloc[0]["Model"]
    boot_top_vs_cox = paired_bootstrap_delta_cindex(
        ds.y_event.to_numpy(), ds.y_time.to_numpy(),
        all_eval_objs[top_model_name]["oof_r1"], best_cox_res["oof_r1"],
        n_boot=2000, seed=cfg.random_seed,
    )

    # Also compute exact inter-model Spearman correlation matrix
    model_names_5 = list(best_models.keys())
    corr_mat = pd.DataFrame(index=model_names_5, columns=model_names_5, dtype=float)
    for m1 in model_names_5:
        for m2 in model_names_5:
            corr_mat.loc[m1, m2] = float(spearmanr(best_models[m1][0]["oof_r1"], best_models[m2][0]["oof_r1"]).statistic)
    corr_mat.to_csv(reports_dir / "tuned_oof_rank_correlation.csv")

    # ------------------------------------------------------------------
    # 7. Fit Final Pipeline on Full Training Data & Save Artifacts
    # ------------------------------------------------------------------
    print(f"\n=== 7. Fitting Final Selected Pipeline: {top_model_name} (Best Single: {best_single_name}) ===")
    X_test, test_ids, test_st = load_test_features(cfg, expected_columns=list(ds.X_train.columns))
    sample_sub = pd.read_csv(cfg.path("sample_submission"))
    assert list(test_ids) == list(sample_sub[cfg.id_col]), "Test ID order does not match sample_submission.csv!"

    fitted_bundle = {}
    test_pred_dict = {}
    test_surv_dict = {}
    train_pred_dict = {}

    # Fit all 4 diverse tuned families on full training set so both final selection & interpretation work cleanly
    # (CoxNet, RSF, EST, GBSA) + CoxPH (tuned) for exact hazard ratio / linear SHAP attribution
    def fit_full_one(label: str, mcfg: dict):
        prep = SurvivalFeaturePreprocessor(**mcfg["prep_kw"])
        X_tr_p = prep.fit_transform(ds.X_train)
        X_te_p = prep.transform(X_test)
        fam = mcfg["family"]
        if fam == "CoxPH":
            m, r_te, s_te = fit_predict_coxph(
                X_tr_p, ds.y_time.to_numpy(), ds.y_event.to_numpy(), X_te_p,
                duration_col=cfg.duration_col, event_col=cfg.event_col,
                penalizer=mcfg["penalizer"], l1_ratio=0.0, time_grid=time_grid,
            )
            r_tr = m.predict_log_partial_hazard(X_tr_p).to_numpy(dtype=float)
        elif fam == "CoxNet":
            m, r_te, s_te = fit_predict_coxnet(
                X_tr_p, ds.y_struct, X_te_p,
                l1_ratio=mcfg["l1_ratio"], alpha=mcfg["alpha"], time_grid=time_grid,
            )
            r_tr = m.predict(X_tr_p).astype(float)
        elif fam == "RSF":
            p = dict(mcfg["params"], n_jobs=-1, random_state=cfg.random_seed)
            m, r_te, s_te = fit_predict_rsf(X_tr_p, ds.y_struct, X_te_p, params=p, time_grid=time_grid)
            r_tr = m.predict(X_tr_p).astype(float)
        elif fam == "EST":
            p = dict(mcfg["params"], n_jobs=-1, random_state=cfg.random_seed)
            m, r_te, s_te = fit_predict_ersf(X_tr_p, ds.y_struct, X_te_p, params=p, time_grid=time_grid)
            r_tr = m.predict(X_tr_p).astype(float)
        elif fam == "GBSA":
            p = dict(mcfg["params"], random_state=cfg.random_seed)
            m, r_te, s_te = fit_predict_gbsa(X_tr_p, ds.y_struct, X_te_p, params=p, time_grid=time_grid)
            r_tr = m.predict(X_tr_p).astype(float)
        else:
            raise ValueError(fam)
        return {"preprocessor": prep, "model": m, "config": mcfg, "X_tr_p": X_tr_p, "X_te_p": X_te_p}, r_tr, r_te, s_te

    for label, (_, mcfg) in best_models.items():
        obj, r_tr, r_te, s_te = fit_full_one(label, mcfg)
        fitted_bundle[label] = obj
        train_pred_dict[label] = r_tr
        test_pred_dict[label] = r_te
        test_surv_dict[label] = s_te

    # Compute final predictions using selected winner
    if top_model_name.startswith("Ensemble"):
        members, method = ens_configs[top_model_name]
        # Standardize test scores using TRAINING mean/std (NEVER test mean/std on n=6!)
        final_test_risk = np.zeros(len(X_test), dtype=float)
        for m in members:
            tr_scores = train_pred_dict[m]
            te_scores = test_pred_dict[m]
            if method == "zscore":
                tr_mu, tr_sd = float(tr_scores.mean()), float(tr_scores.std())
                final_test_risk += (te_scores - tr_mu) / (tr_sd if tr_sd > 1e-12 else 1.0)
            else:
                # Percentile position relative to training risk distribution (strictly leak-free!)
                final_test_risk += np.array([float(np.mean(tr_scores <= v)) for v in te_scores])
        final_test_risk /= len(members)
        final_test_surv = np.mean([test_surv_dict[m] for m in members], axis=0)
        save_payload = {
            "selected_model_name": top_model_name,
            "is_ensemble": True,
            "members": members,
            "method": method,
            "time_grid": time_grid,
            "components": {
                m: {
                    "preprocessor": fitted_bundle[m]["preprocessor"],
                    "model": fitted_bundle[m]["model"],
                    "config": {k: v for k, v in fitted_bundle[m]["config"].items() if k != "prep_kw"},
                    "train_score_mean": float(train_pred_dict[m].mean()),
                    "train_score_std": float(train_pred_dict[m].std()),
                    "train_scores_ref": train_pred_dict[m],
                }
                for m in members
            },
        }
    else:
        obj = fitted_bundle[top_model_name]
        final_test_risk = test_pred_dict[top_model_name]
        final_test_surv = test_surv_dict[top_model_name]
        save_payload = {
            "selected_model_name": top_model_name,
            "is_ensemble": False,
            "time_grid": time_grid,
            "preprocessor": obj["preprocessor"],
            "model": obj["model"],
            "config": {k: v for k, v in obj["config"].items() if k != "prep_kw"},
        }

    model_path = models_dir / "final_survival_model.joblib"
    joblib.dump(save_payload, model_path)
    print(f"Saved final model bundle to {model_path} ({model_path.stat().st_size:,} bytes)")

    # ------------------------------------------------------------------
    # 8. Feature Importance & Linear Shapley Attribution
    # ------------------------------------------------------------------
    print("\n=== 8. Computing Censoring-Aware Permutation Importance & Linear Shapley Attributions ===")
    # Permutation importance for best single tree/boosting model on Repeat-1 Fold-1 validation?
    # Better: average across ALL 5 folds of repeat 1 (strictly OOF, zero training bias!)
    bs_cfg = best_models[best_single_name][1]
    r1_splits = [(f, tr, va) for r, f, tr, va in rep_splits if r == 1]
    perm_accum: dict[str, list[float]] = {}
    for fold, tr_idx, va_idx in r1_splits:
        prep = SurvivalFeaturePreprocessor(**bs_cfg["prep_kw"])
        Xtr = prep.fit_transform(ds.X_train.iloc[tr_idx])
        Xva = prep.transform(ds.X_train.iloc[va_idx])
        ystr = ds.y_struct[tr_idx]
        ysva = ds.y_struct[va_idx]
        fam = bs_cfg["family"]
        if fam == "RSF":
            m, _, _ = fit_predict_rsf(Xtr, ystr, Xva, params=dict(bs_cfg["params"], n_jobs=-1, random_state=cfg.random_seed + fold))
        elif fam == "EST":
            m, _, _ = fit_predict_ersf(Xtr, ystr, Xva, params=dict(bs_cfg["params"], n_jobs=-1, random_state=cfg.random_seed + fold))
        elif fam == "GBSA":
            m, _, _ = fit_predict_gbsa(Xtr, ystr, Xva, params=dict(bs_cfg["params"], random_state=cfg.random_seed + fold))
        elif fam == "CoxNet":
            m, _, _ = fit_predict_coxnet(Xtr, ystr, Xva, l1_ratio=bs_cfg["l1_ratio"], alpha=bs_cfg["alpha"])
        else:
            continue
        pi = permutation_importance(m, Xva, ysva, n_repeats=10, random_state=cfg.random_seed + fold, n_jobs=-1)
        for col, imp in zip(Xva.columns, pi.importances_mean):
            perm_accum.setdefault(col, []).append(float(imp))

    perm_df = pd.DataFrame([
        {"Feature": col, "Perm_Importance_Mean": float(np.mean(vals)), "Perm_Importance_Std": float(np.std(vals, ddof=1)), "Folds_Present": len(vals)}
        for col, vals in perm_accum.items()
    ]).sort_values("Perm_Importance_Mean", ascending=False).reset_index(drop=True)
    perm_df.to_csv(reports_dir / "feature_importance_permutation.csv", index=False)

    # Exact linear coefficients / Shapley values from full CoxNet & tuned CoxPH
    cn_obj = fitted_bundle["CoxNet (tuned)"]
    cn_coefs = cn_obj["model"].coef_
    if cn_coefs.ndim == 2:
        cn_coefs = cn_coefs[:, -1]
    cn_coefs = np.asarray(cn_coefs, dtype=float).ravel()
    cn_df = pd.DataFrame({
        "Feature": cn_obj["X_tr_p"].columns,
        "CoxNet_Coef": cn_coefs,
        "Abs_Coef": np.abs(cn_coefs),
        "CoxNet_HR_per_1SD": np.exp(cn_coefs),
    }).sort_values("Abs_Coef", ascending=False).reset_index(drop=True)
    cn_df.to_csv(reports_dir / "coxnet_selected_features.csv", index=False)
    print(f"CoxNet non-zero features: {int((cn_df['Abs_Coef'] > 1e-8).sum())} / {len(cn_df)}")

    # Exact linear Shapley values phi_ij = beta_j * (x_ij - mean_j) for tuned CoxNet on test set & train set
    X_cn_tr = cn_obj["X_tr_p"]
    X_cn_te = cn_obj["X_te_p"]
    cn_shap_tr = (X_cn_tr.to_numpy() - X_cn_tr.to_numpy().mean(axis=0)) * cn_coefs
    cn_shap_te = (X_cn_te.to_numpy() - X_cn_tr.to_numpy().mean(axis=0)) * cn_coefs
    pd.DataFrame(cn_shap_te, index=test_ids, columns=X_cn_te.columns).to_csv(reports_dir / "test_coxnet_exact_shap.csv")

    mean_abs_shap = np.abs(cn_shap_tr).mean(axis=0)
    shap_summary = pd.DataFrame({
        "Feature": X_cn_tr.columns,
        "Mean_Abs_Exact_SHAP": mean_abs_shap,
        "CoxNet_Coef": cn_coefs,
        "HR_per_1SD": np.exp(cn_coefs),
    }).sort_values("Mean_Abs_Exact_SHAP", ascending=False).reset_index(drop=True)
    shap_summary.to_csv(reports_dir / "coxnet_exact_shap_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 9. Generate Final Submission & Detailed Test Prediction Table
    # ------------------------------------------------------------------
    sub_df = pd.DataFrame({
        cfg.id_col: test_ids,
        "prediction": final_test_risk,
    })
    assert list(sub_df.columns) == list(sample_sub.columns), "Column mismatch vs sample_submission!"
    assert len(sub_df) == len(sample_sub) == 6, "Row count mismatch!"
    assert (sub_df[cfg.id_col].values == sample_sub[cfg.id_col].values).all(), "USUBJID mismatch!"
    assert sub_df["prediction"].notna().all() and np.isfinite(sub_df["prediction"]).all(), "Invalid predictions!"

    sub_path = cfg.path("final_submission")
    sub_df.to_csv(sub_path, index=False)

    # Detailed test summary (strictly for interpretability — never used for training/selection!)
    t_idxs = {h: int(np.argmin(np.abs(time_grid - h))) for h in [365, 730, 1095, 1460]}
    test_detail = pd.DataFrame({
        cfg.id_col: test_ids,
        cfg.study_col: test_st,
        "In_Train_StudyType": test_st.isin(ds.train_studytype.unique()),
        "Final_Risk_Score": final_test_risk,
        "Pred_S_1Y": final_test_surv[:, t_idxs[365]],
        "Pred_S_2Y": final_test_surv[:, t_idxs[730]],
        "Pred_S_3Y": final_test_surv[:, t_idxs[1095]],
        "Pred_S_4Y": final_test_surv[:, t_idxs[1460]],
    })
    for m_lbl in ["CoxPH (tuned)", "CoxNet (tuned)", "RSF (tuned)", "ExtraSurvivalTrees (tuned)", "GBSA (tuned)"]:
        test_detail[m_lbl.split(" ")[0] + "_Risk"] = test_pred_dict[m_lbl]
    test_detail.to_csv(reports_dir / "test_predictions_detailed.csv", index=False)

    meta = {
        "selected_model": top_model_name,
        "best_single_model": best_single_name,
        "boot_top_vs_tuned_cox": boot_top_vs_cox,
        "submission_path": str(sub_path.relative_to(ROOT)),
        "prediction_direction": "Higher prediction = higher progression risk (shorter expected progression-free survival after Day 99)",
        "n_train": len(ds.X_train),
        "n_events": int(ds.y_event.sum()),
        "n_test": len(X_test),
        "n_raw_features": ds.X_train.shape[1],
        "n_tuning_trials": len(tuning_df),
    }
    (reports_dir / "final_experiment_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Final Submission Verification ===")
    print(f"Saved: {sub_path}")
    print(sub_df.to_string(index=False))
    print("\n=== Detailed Test Predictions (with STUDYTYPE domain-shift flag) ===")
    print(test_detail[[cfg.id_col, cfg.study_col, "In_Train_StudyType", "Final_Risk_Score", "Pred_S_1Y", "Pred_S_2Y", "Pred_S_3Y"]].to_string(index=False))
    print("\nALL EXPERIMENTS, MODEL SAVING, INTERPRETATION, AND SUBMISSION COMPLETED!")


if __name__ == "__main__":
    main()
