"""Semi-parametric linear survival models (CoxPH & Elastic-Net CoxNet)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from sksurv.linear_model import CoxnetSurvivalAnalysis


def fit_predict_coxph(
    X_tr: pd.DataFrame,
    t_tr: np.ndarray,
    e_tr: np.ndarray,
    X_va: pd.DataFrame,
    duration_col: str = "TIME_AFTER_DAY99",
    event_col: str = "EVENT",
    penalizer: float = 0.1,
    l1_ratio: float = 0.0,
    time_grid: np.ndarray | None = None,
) -> tuple[CoxPHFitter, np.ndarray, np.ndarray | None]:
    """Fit lifelines CoxPHFitter and return (model, val_log_partial_hazard, val_surv_matrix)."""
    df_tr = X_tr.copy()
    df_tr[duration_col] = t_tr
    df_tr[event_col] = e_tr
    model = CoxPHFitter(penalizer=penalizer, l1_ratio=l1_ratio)
    model.fit(df_tr, duration_col=duration_col, event_col=event_col)
    risk_va = model.predict_log_partial_hazard(X_va).to_numpy(dtype=float)
    surv_va = None
    if time_grid is not None:
        surv_va = np.clip(model.predict_survival_function(X_va, times=time_grid).to_numpy().T, 0.0, 1.0)
    return model, risk_va, surv_va


def fit_predict_coxnet(
    X_tr: pd.DataFrame,
    y_struct_tr: np.ndarray,
    X_va: pd.DataFrame,
    l1_ratio: float = 0.5,
    alpha: float | None = None,
    alpha_min_ratio: float = 0.05,
    n_alphas: int = 40,
    time_grid: np.ndarray | None = None,
) -> tuple[CoxnetSurvivalAnalysis, np.ndarray, np.ndarray | None]:
    """Fit sksurv CoxnetSurvivalAnalysis (Elastic-Net Cox) with survival function support."""
    if alpha is not None:
        # Warm-start down a short decreasing path if alpha is small for numerical stability
        model = CoxnetSurvivalAnalysis(
            l1_ratio=l1_ratio,
            alphas=[float(alpha)],
            fit_baseline_model=(time_grid is not None),
            max_iter=100000,
        )
        try:
            model.fit(X_tr, y_struct_tr)
        except Exception:
            path = np.geomspace(max(float(alpha) * 10.0, 0.5), float(alpha), num=15)
            model = CoxnetSurvivalAnalysis(
                l1_ratio=l1_ratio,
                alphas=path,
                fit_baseline_model=(time_grid is not None),
                max_iter=100000,
            )
            model.fit(X_tr, y_struct_tr)
            alpha = float(path[-1])
        risk_va = model.predict(X_va, alpha=float(alpha)).astype(float)
        surv_va = None
        if time_grid is not None:
            funcs = model.predict_survival_function(X_va, alpha=float(alpha), return_array=False)
            surv_va = np.empty((len(X_va), len(time_grid)), dtype=float)
            for i, fn in enumerate(funcs):
                t_clip = np.clip(time_grid, fn.domain[0], fn.domain[1])
                surv_va[i, :] = np.clip(fn(t_clip), 0.0, 1.0)
        return model, risk_va, surv_va
    model = CoxnetSurvivalAnalysis(
        l1_ratio=l1_ratio,
        alpha_min_ratio=alpha_min_ratio,
        n_alphas=n_alphas,
        fit_baseline_model=(time_grid is not None),
        max_iter=100000,
    )
    model.fit(X_tr, y_struct_tr)
    risk_va = model.predict(X_va).astype(float)
    surv_va = None
    if time_grid is not None:
        funcs = model.predict_survival_function(X_va, return_array=False)
        surv_va = np.empty((len(X_va), len(time_grid)), dtype=float)
        for i, fn in enumerate(funcs):
            t_clip = np.clip(time_grid, fn.domain[0], fn.domain[1])
            surv_va[i, :] = np.clip(fn(t_clip), 0.0, 1.0)
    return model, risk_va, surv_va
