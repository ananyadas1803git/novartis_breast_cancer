"""Tree-ensemble survival models (RSF, Extra Survival Trees, Gradient Boosting Survival)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sksurv.ensemble import (
    ExtraSurvivalTrees,
    GradientBoostingSurvivalAnalysis,
    RandomSurvivalForest,
)


def _eval_surv_funcs(model, X_va: pd.DataFrame, time_grid: np.ndarray) -> np.ndarray:
    funcs = model.predict_survival_function(X_va, return_array=False)
    out = np.empty((len(X_va), len(time_grid)), dtype=float)
    for i, fn in enumerate(funcs):
        t_clip = np.clip(time_grid, fn.domain[0], fn.domain[1])
        out[i, :] = np.clip(fn(t_clip), 0.0, 1.0)
    return out


def fit_predict_rsf(
    X_tr: pd.DataFrame,
    y_struct_tr: np.ndarray,
    X_va: pd.DataFrame,
    params: dict | None = None,
    time_grid: np.ndarray | None = None,
):
    model = RandomSurvivalForest(**(params or {}))
    model.fit(X_tr, y_struct_tr)
    risk_va = model.predict(X_va).astype(float)
    surv_va = _eval_surv_funcs(model, X_va, time_grid) if time_grid is not None else None
    return model, risk_va, surv_va


def fit_predict_ersf(
    X_tr: pd.DataFrame,
    y_struct_tr: np.ndarray,
    X_va: pd.DataFrame,
    params: dict | None = None,
    time_grid: np.ndarray | None = None,
):
    model = ExtraSurvivalTrees(**(params or {}))
    model.fit(X_tr, y_struct_tr)
    risk_va = model.predict(X_va).astype(float)
    surv_va = _eval_surv_funcs(model, X_va, time_grid) if time_grid is not None else None
    return model, risk_va, surv_va


def fit_predict_gbsa(
    X_tr: pd.DataFrame,
    y_struct_tr: np.ndarray,
    X_va: pd.DataFrame,
    params: dict | None = None,
    time_grid: np.ndarray | None = None,
):
    model = GradientBoostingSurvivalAnalysis(**(params or {}))
    model.fit(X_tr, y_struct_tr)
    risk_va = model.predict(X_va).astype(float)
    surv_va = _eval_surv_funcs(model, X_va, time_grid) if time_grid is not None else None
    return model, risk_va, surv_va
