"""Reproducible baseline trainer reproducing 08_baseline_models.ipynb and saving OOF artifacts."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.cv import make_stratified_group_splits, save_folds_csv
from src.features import load_training_dataset
from src.metrics import compute_harrell_cindex
from src.models.cox import fit_predict_coxph
from src.models.gbm import fit_predict_rsf
from src.preprocessing import SurvivalFeaturePreprocessor


def main() -> None:
    warnings.filterwarnings("ignore")
    cfg = load_config(ROOT)
    ds = load_training_dataset(cfg)

    splits = make_stratified_group_splits(
        ds.X_train, ds.y_event, ds.train_ids, n_splits=cfg.n_splits, random_state=cfg.random_seed
    )
    save_folds_csv(ds.train_ids, splits, cfg.path("folds_file"), id_col=cfg.id_col)

    time_grid = np.arange(
        cfg.raw["evaluation"]["time_grid_start"],
        cfg.raw["evaluation"]["time_grid_stop"] + 1,
        cfg.raw["evaluation"]["time_grid_step"],
        dtype=float,
    )

    oof_cox = np.full(len(ds.X_train), np.nan)
    oof_rsf = np.full(len(ds.X_train), np.nan)
    oof_cox_surv = np.full((len(ds.X_train), len(time_grid)), np.nan)
    oof_rsf_surv = np.full((len(ds.X_train), len(time_grid)), np.nan)

    cox_scores, rsf_scores = [], []
    cox_cfg = cfg.raw["baseline_models"]["coxph"]
    rsf_cfg = dict(cfg.raw["baseline_models"]["rsf"])

    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        X_tr, X_va = ds.X_train.iloc[tr_idx], ds.X_train.iloc[va_idx]
        t_tr, t_va = ds.y_time.iloc[tr_idx].to_numpy(), ds.y_time.iloc[va_idx].to_numpy()
        e_tr, e_va = ds.y_event.iloc[tr_idx].to_numpy(), ds.y_event.iloc[va_idx].to_numpy()

        # CoxPH
        p_cox = SurvivalFeaturePreprocessor(categorical_cols=cfg.categorical_ohe_cols, scale=True)
        X_tr_c, X_va_c = p_cox.fit_transform(X_tr), p_cox.transform(X_va)
        _, r_c, s_c = fit_predict_coxph(
            X_tr_c, t_tr, e_tr, X_va_c,
            duration_col=cfg.duration_col, event_col=cfg.event_col,
            penalizer=cox_cfg["penalizer"], l1_ratio=cox_cfg["l1_ratio"],
            time_grid=time_grid,
        )
        oof_cox[va_idx] = r_c
        oof_cox_surv[va_idx] = s_c
        c_cox = compute_harrell_cindex(e_va, t_va, r_c)
        cox_scores.append(c_cox)

        # RSF
        p_rsf = SurvivalFeaturePreprocessor(categorical_cols=cfg.categorical_ohe_cols, scale=False)
        X_tr_r, X_va_r = p_rsf.fit_transform(X_tr), p_rsf.transform(X_va)
        params = dict(rsf_cfg, n_jobs=-1, random_state=cfg.random_seed + fold)
        _, r_r, s_r = fit_predict_rsf(X_tr_r, ds.y_struct[tr_idx], X_va_r, params=params, time_grid=time_grid)
        oof_rsf[va_idx] = r_r
        oof_rsf_surv[va_idx] = s_r
        c_rsf = compute_harrell_cindex(e_va, t_va, r_r)
        rsf_scores.append(c_rsf)

        print(f"Fold {fold}: CoxPH C={c_cox:.4f} | RSF C={c_rsf:.4f}")

    oof_dir = cfg.path("oof_dir")
    oof_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        cfg.id_col: ds.train_ids,
        "cox_oof_risk": oof_cox,
        "rsf_oof_risk": oof_rsf,
    }).to_csv(oof_dir / "baseline_oof_predictions.csv", index=False)

    t_cols = [f"t_{int(t)}" for t in time_grid]
    pd.DataFrame(oof_cox_surv, index=ds.train_ids, columns=t_cols).to_csv(oof_dir / "baseline_cox_oof_survival.csv")
    pd.DataFrame(oof_rsf_surv, index=ds.train_ids, columns=t_cols).to_csv(oof_dir / "baseline_rsf_oof_survival.csv")

    print(f"\nSaved folds to {cfg.path('folds_file')}")
    print(f"Saved OOF predictions & survival curves to {oof_dir}")
    print(f"Mean 5-Fold C -> CoxPH: {np.mean(cox_scores):.4f} ± {np.std(cox_scores, ddof=1):.4f} | RSF: {np.mean(rsf_scores):.4f} ± {np.std(rsf_scores, ddof=1):.4f}")


if __name__ == "__main__":
    main()
