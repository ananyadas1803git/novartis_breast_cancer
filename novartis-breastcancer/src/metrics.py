"""Censoring-aware survival evaluation metrics and bootstrap inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.utils import concordance_index as lifelines_cindex
from sksurv.metrics import (
    brier_score,
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)


def compute_harrell_cindex(
    event: np.ndarray,
    time_vals: np.ndarray,
    risk_scores: np.ndarray,
    cross_check: bool = False,
) -> float:
    """Harrell's C-index where higher risk_scores indicate shorter expected survival."""
    c_sk = float(
        concordance_index_censored(
            event.astype(bool),
            time_vals.astype(float),
            risk_scores.astype(float),
        )[0]
    )
    if cross_check:
        c_ll = float(lifelines_cindex(time_vals.astype(float), -risk_scores.astype(float), event.astype(int)))
        assert np.isclose(c_sk, c_ll, atol=1e-8), f"C-index mismatch: sksurv={c_sk:.8f}, lifelines={c_ll:.8f}"
    return c_sk


def compute_uno_ipcw_cindex(
    y_struct_train: np.ndarray,
    y_struct_test: np.ndarray,
    risk_scores: np.ndarray,
    tau: float = 1460.0,
) -> float:
    """Uno's IPCW C-index truncated at horizon tau."""
    return float(concordance_index_ipcw(y_struct_train, y_struct_test, risk_scores, tau=tau)[0])


def compute_ibs_and_auc(
    y_struct: np.ndarray,
    risk_scores: np.ndarray,
    surv_matrix: np.ndarray,
    time_grid: np.ndarray,
    horizons: np.ndarray,
) -> dict[str, object]:
    """Compute Integrated Brier Score (vs KM null) and mean time-dependent AUC."""
    e_np = y_struct["event"].astype(int)
    t_np = y_struct["time"].astype(float)

    km = KaplanMeierFitter().fit(t_np, e_np)
    km_curve = np.array([float(km.predict(t)) for t in time_grid])
    km_mat = np.tile(km_curve, (len(t_np), 1))

    _, bs_model = brier_score(y_struct, y_struct, surv_matrix, time_grid)
    _, bs_km = brier_score(y_struct, y_struct, km_mat, time_grid)
    ibs_model = float(integrated_brier_score(y_struct, y_struct, surv_matrix, time_grid))
    ibs_km = float(integrated_brier_score(y_struct, y_struct, km_mat, time_grid))
    td_auc, mean_auc = cumulative_dynamic_auc(y_struct, y_struct, risk_scores, horizons)

    return {
        "ibs": ibs_model,
        "ibs_km_null": ibs_km,
        "ibs_skill_pct": 100.0 * (1.0 - ibs_model / ibs_km),
        "brier_curve": bs_model,
        "brier_km_curve": bs_km,
        "td_auc": td_auc,
        "mean_td_auc": float(mean_auc),
    }


def paired_bootstrap_delta_cindex(
    event: np.ndarray,
    time_vals: np.ndarray,
    risk_a: np.ndarray,
    risk_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Stratified paired bootstrap test for C(risk_a) - C(risk_b)."""
    rng = np.random.default_rng(seed)
    idx_ev = np.where(event == 1)[0]
    idx_ce = np.where(event == 0)[0]
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        s_idx = np.concatenate([
            rng.choice(idx_ev, size=len(idx_ev), replace=True),
            rng.choice(idx_ce, size=len(idx_ce), replace=True),
        ])
        ca = compute_harrell_cindex(event[s_idx], time_vals[s_idx], risk_a[s_idx])
        cb = compute_harrell_cindex(event[s_idx], time_vals[s_idx], risk_b[s_idx])
        deltas[b] = ca - cb
    obs = compute_harrell_cindex(event, time_vals, risk_a) - compute_harrell_cindex(event, time_vals, risk_b)
    ci_lo, ci_hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_val = min(1.0, 2.0 * min(float(np.mean(deltas <= 0)), float(np.mean(deltas >= 0))))
    return {"delta": obs, "ci_low": ci_lo, "ci_high": ci_hi, "p_value": p_val}


def evaluate_by_studytype(
    study_series: pd.Series,
    event: np.ndarray,
    time_vals: np.ndarray,
    risk_dict: dict[str, np.ndarray],
    expected_studies: list | None = None,
    min_samples: int = 10,
    min_events: int = 5,
) -> pd.DataFrame:
    """Evaluate OOF Harrell's C-index per STUDYTYPE with explicit edge-case handling."""
    all_studies = sorted(set(study_series.dropna().unique().tolist()) | set(expected_studies or []))
    rows = []
    for st in all_studies:
        mask = (study_series == st).to_numpy()
        n = int(mask.sum())
        n_ev = int(event[mask].sum()) if n > 0 else 0
        if n == 0:
            status = "Not present in training data (cannot evaluate)"
        elif n < min_samples:
            status = f"Insufficient samples (n={n} < {min_samples})"
        elif n_ev < min_events:
            status = f"Insufficient events (events={n_ev} < {min_events})"
        else:
            status = "Evaluated (OOF)"
        for name, risk in risk_dict.items():
            c_val = np.nan if status != "Evaluated (OOF)" else compute_harrell_cindex(event[mask], time_vals[mask], risk[mask])
            rows.append({
                "STUDYTYPE": st,
                "Model": name,
                "N_Samples": n,
                "N_Events": n_ev,
                "OOF_C_Index": c_val,
                "Status": status,
            })
    return pd.DataFrame(rows)
