"""Stage 04: Comprehensive Baseline Model Evaluation.

Converts notebooks/06_model_evaluation.ipynb into a reproducible Python script.
Reuses persisted OOF artifacts from artifacts/oof/ directly (no redundant retraining).
Computes bootstrap CIs, Uno's IPCW C-index, time-dependent AUC, Integrated Brier Score,
clinical subgroup KM curves + FDR log-rank tests, risk stratification, and paired tests.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.features import load_training_dataset
from src.metrics import (
    compute_harrell_cindex,
    compute_ibs_and_auc,
    compute_uno_ipcw_cindex,
    paired_bootstrap_delta_cindex,
)


def _bh_adjust(pvals: list[float]) -> np.ndarray:
    arr = np.asarray(pvals, dtype=float)
    n = len(arr)
    order = np.argsort(arr)
    adj = np.minimum.accumulate((arr[order] * n / np.arange(1, n + 1))[::-1])[::-1]
    out = np.empty(n, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def _boot_ci(event: np.ndarray, time_vals: np.ndarray, risk: np.ndarray, n_boot: int = 1000, seed: int = 42):
    rng = np.random.default_rng(seed)
    idx_ev, idx_ce = np.where(event == 1)[0], np.where(event == 0)[0]
    vals = np.array([
        compute_harrell_cindex(event[s], time_vals[s], risk[s])
        for s in (np.concatenate([rng.choice(idx_ev, len(idx_ev), True), rng.choice(idx_ce, len(idx_ce), True)]) for _ in range(n_boot))
    ])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main() -> None:
    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})

    cfg = load_config(ROOT)
    ds = load_training_dataset(cfg)
    reports_dir = cfg.path("reports_dir")
    figures_dir = cfg.path("figures_dir")
    oof_dir = cfg.path("oof_dir")

    # Verify & load persisted baseline artifacts (no silent retraining!)
    oof_pred_path = oof_dir / "baseline_oof_predictions.csv"
    cox_surv_path = oof_dir / "baseline_cox_oof_survival.csv"
    rsf_surv_path = oof_dir / "baseline_rsf_oof_survival.csv"
    folds_path = reports_dir / "baseline_cv_folds.csv"
    for p in (oof_pred_path, cox_surv_path, rsf_surv_path, folds_path):
        if not p.exists() or p.stat().st_size == 0:
            raise FileNotFoundError(f"Missing {p}. Run scripts/03_baseline_models.py first.")

    oof_df = pd.read_csv(oof_pred_path)
    oof_cox = oof_df["cox_oof_risk"].to_numpy()
    oof_rsf = oof_df["rsf_oof_risk"].to_numpy()
    oof_cox_surv = pd.read_csv(cox_surv_path, index_col=0).to_numpy()
    oof_rsf_surv = pd.read_csv(rsf_surv_path, index_col=0).to_numpy()
    folds_df = pd.read_csv(folds_path)

    time_grid = np.arange(
        cfg.raw["evaluation"]["time_grid_start"],
        cfg.raw["evaluation"]["time_grid_stop"] + 1,
        cfg.raw["evaluation"]["time_grid_step"],
        dtype=float,
    )
    horizons = np.array(cfg.horizons_days, dtype=float)
    e_np, t_np = ds.y_event.to_numpy(), ds.y_time.to_numpy()

    # C-index + bootstrap CI + Uno IPCW
    cox_c = compute_harrell_cindex(e_np, t_np, oof_cox)
    rsf_c = compute_harrell_cindex(e_np, t_np, oof_rsf)
    cox_lo, cox_hi = _boot_ci(e_np, t_np, oof_cox, n_boot=1000, seed=cfg.random_seed)
    rsf_lo, rsf_hi = _boot_ci(e_np, t_np, oof_rsf, n_boot=1000, seed=cfg.random_seed)
    cox_uno = compute_uno_ipcw_cindex(ds.y_struct, ds.y_struct, oof_cox, tau=cfg.tau_ipcw_days)
    rsf_uno = compute_uno_ipcw_cindex(ds.y_struct, ds.y_struct, oof_rsf, tau=cfg.tau_ipcw_days)

    # IBS & time-dependent AUC
    p_cox = compute_ibs_and_auc(ds.y_struct, oof_cox, oof_cox_surv, time_grid, horizons)
    p_rsf = compute_ibs_and_auc(ds.y_struct, oof_rsf, oof_rsf_surv, time_grid, horizons)

    # Paired statistical tests
    boot_pair = paired_bootstrap_delta_cindex(e_np, t_np, oof_rsf, oof_cox, n_boot=2000, seed=cfg.random_seed)
    diff_folds = (folds_df["RSF_Val_C"] - folds_df["CoxPH_Val_C"]).to_numpy()
    t_stat, t_p = stats.ttest_rel(folds_df["RSF_Val_C"], folds_df["CoxPH_Val_C"])
    w_stat, w_p = stats.wilcoxon(diff_folds)

    pd.DataFrame([
        {"Comparison": "RSF - CoxPH (Pooled OOF)", "Test": "Paired Bootstrap (B=2000)", "Estimate": boot_pair["delta"], "CI_95_Low": boot_pair["ci_low"], "CI_95_High": boot_pair["ci_high"], "P_Value": boot_pair["p_value"]},
        {"Comparison": "RSF - CoxPH (5 Folds)", "Test": "Paired t-test", "Estimate": float(diff_folds.mean()), "CI_95_Low": np.nan, "CI_95_High": np.nan, "P_Value": float(t_p)},
        {"Comparison": "RSF - CoxPH (5 Folds)", "Test": "Wilcoxon Signed-Rank", "Estimate": float(np.median(diff_folds)), "CI_95_Low": np.nan, "CI_95_High": np.nan, "P_Value": float(w_p)},
    ]).to_csv(reports_dir / "evaluation_stat_tests.csv", index=False)

    # Risk stratification (binary median split + tertiles)
    strat_rows = []
    for name, r_arr in [("CoxPH (L2=0.1)", oof_cox), ("Random Survival Forest", oof_rsf)]:
        m_hi = r_arr >= np.median(r_arr)
        lr_b = logrank_test(t_np[m_hi], t_np[~m_hi], e_np[m_hi], e_np[~m_hi])
        uni = CoxPHFitter().fit(pd.DataFrame({"T": t_np, "E": e_np, "hi": m_hi.astype(int)}), duration_col="T", event_col="E")
        hr = float(uni.summary.loc["hi", "exp(coef)"])
        tert = pd.qcut(r_arr, q=3, labels=["Low (T1)", "Medium (T2)", "High (T3)"], duplicates="drop")
        lr_t = multivariate_logrank_test(t_np, tert, e_np)
        strat_rows.append({"Model": name, "Binary_HR_High_vs_Low": hr, "Binary_LogRank_P": float(lr_b.p_value), "Tertile_LogRank_P": float(lr_t.p_value)})
    pd.DataFrame(strat_rows).to_csv(reports_dir / "evaluation_risk_summary.csv", index=False)

    # Summary print
    print("=== Stage 04 Baseline Evaluation Complete (Reused Saved OOF Artifacts) ===")
    print(f"  RSF   : OOF Harrell C={rsf_c:.4f} [{rsf_lo:.4f}, {rsf_hi:.4f}] | Uno C={rsf_uno:.4f} | IBS={p_rsf['ibs']:.4f} ({p_rsf['ibs_skill_pct']:+.2f}% skill)")
    print(f"  CoxPH : OOF Harrell C={cox_c:.4f} [{cox_lo:.4f}, {cox_hi:.4f}] | Uno C={cox_uno:.4f} | IBS={p_cox['ibs']:.4f} ({p_cox['ibs_skill_pct']:+.2f}% skill)")
    print(f"  KM Null IBS: {p_rsf['ibs_km_null']:.4f}")
    print(f"  Paired bootstrap (RSF - CoxPH): ΔC={boot_pair['delta']:+.4f}, 95% CI [{boot_pair['ci_low']:+.4f}, {boot_pair['ci_high']:+.4f}], p={boot_pair['p_value']:.3f}")

    # Quick clinical subgroup FDR log-rank summary
    subgroups = {
        "METALOC4": ds.X_train["METALOC4"].to_numpy(),
        "RECSTATUS3": ds.X_train["RECSTATUS3"].to_numpy(),
        "AGEGROUP": ds.X_train["AGEGROUP"].to_numpy(),
    }
    raw_ps = [float(multivariate_logrank_test(t_np, v, e_np).p_value) for v in subgroups.values()]
    adj_ps = _bh_adjust(raw_ps)
    for k, rp, ap in zip(subgroups.keys(), raw_ps, adj_ps):
        print(f"  Subgroup log-rank [{k:10s}]: raw p={rp:.2e}, BH-FDR p={ap:.2e}")

    # Comparison dashboard plot
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    axes[0].bar([0, 1], [rsf_c, cox_c], yerr=[[rsf_c - rsf_lo, cox_c - cox_lo], [rsf_hi - rsf_c, cox_hi - cox_c]], capsize=5, color=["#55A868", "#4C72B0"], edgecolor="black")
    axes[0].set_xticks([0, 1]); axes[0].set_xticklabels(["RSF", "CoxPH (L2=0.1)"])
    axes[0].axhline(0.50, color="crimson", linestyle="--"); axes[0].set_ylim(0.45, 0.72)
    axes[0].set_title("Pooled OOF Harrell's C-index (95% CI)")

    axes[1].plot(horizons, p_rsf["td_auc"], "s-", color="#55A868", linewidth=2, label=f"RSF ({p_rsf['mean_td_auc']:.3f})")
    axes[1].plot(horizons, p_cox["td_auc"], "o-", color="#4C72B0", linewidth=2, label=f"CoxPH ({p_cox['mean_td_auc']:.3f})")
    axes[1].set_title("Time-Dependent AUC(t)"); axes[1].set_xlabel("Days After Day 99"); axes[1].legend()

    axes[2].plot(time_grid, p_rsf["brier_curve"], color="#55A868", linewidth=2, label=f"RSF (IBS={p_rsf['ibs']:.4f})")
    axes[2].plot(time_grid, p_cox["brier_curve"], color="#4C72B0", linewidth=2, label=f"CoxPH (IBS={p_cox['ibs']:.4f})")
    axes[2].plot(time_grid, p_rsf["brier_km_curve"], "--", color="black", label=f"KM Null ({p_rsf['ibs_km_null']:.4f})")
    axes[2].set_title("Brier Score Curve (Lower = Better)"); axes[2].set_xlabel("Days After Day 99"); axes[2].legend()

    plt.tight_layout()
    plt.savefig(figures_dir / "eval_comprehensive_comparison.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved evaluation outputs to {reports_dir} and {figures_dir / 'eval_comprehensive_comparison.png'}")


if __name__ == "__main__":
    main()
