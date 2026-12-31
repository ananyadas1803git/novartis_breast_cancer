"""Stage 05: Model Tuning Comparison & Survival Interpretation.

Converts notebooks/09_model_tuning_and_interpretation.ipynb into a reproducible script.
Pass --run-tuning to re-execute the full Repeated 5x5 CV tuning suite (scripts/run_experiment.py).
Without --run-tuning, loads the saved reports/*.csv outputs directly and refreshes
all tuning & interpretation figures cleanly.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Tuning comparison & survival interpretation stage.")
    parser.add_argument("--run-tuning", action="store_true", help="Re-run scripts/run_experiment.py first.")
    args = parser.parse_args()

    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})

    if args.run_tuning:
        print("Running full Repeated 5x5 CV tuning pipeline (scripts/run_experiment.py)...")
        subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiment.py")], check=True)

    cfg = load_config(ROOT)
    reports_dir = cfg.path("reports_dir")
    figures_dir = cfg.path("figures_dir")
    figures_dir.mkdir(parents=True, exist_ok=True)

    tuning_df = pd.read_csv(reports_dir / "tuning_results.csv")
    comp_df = pd.read_csv(reports_dir / "model_comparison_tuned.csv")
    perm_df = pd.read_csv(reports_dir / "feature_importance_permutation.csv")
    shap_df = pd.read_csv(reports_dir / "coxnet_exact_shap_summary.csv")
    corr_df = pd.read_csv(reports_dir / "tuned_oof_rank_correlation.csv", index_col=0)
    meta = json.loads((reports_dir / "final_experiment_metadata.json").read_text(encoding="utf-8"))

    print(f"=== Stage 05 Summary ({len(tuning_df)} trials, Repeated 5x5 StratifiedGroupKFold) ===")
    print(f"Selected final model : {meta['selected_model']}")
    print(f"Best single model    : {meta['best_single_model']}")
    bt = meta["boot_top_vs_tuned_cox"]
    print(f"Bootstrap vs CoxPH   : ΔC={bt['delta']:+.4f}, 95% CI [{bt['ci_low']:+.4f}, {bt['ci_high']:+.4f}], p={bt['p_value']:.3f}")
    print("\nTop models:")
    print(comp_df[["Model", "Rep5x5_Mean_C", "Rep5x5_Std_C", "IBS_30_1470d", "Overfit_Gap"]].to_string(index=False))

    # Figure 1: Tuning landscape
    best_fam = tuning_df.sort_values("Rep5x5_Mean_C", ascending=False).groupby("Family", as_index=False).first()
    fam_order = best_fam.sort_values("Rep5x5_Mean_C", ascending=False)["Family"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sns.boxplot(data=tuning_df, x="Family", y="Rep5x5_Mean_C", hue="Preprocessing", order=fam_order, ax=axes[0])
    axes[0].set_title("Repeated 5×5 CV C-index by Family & Preprocessing")
    sns.scatterplot(data=tuning_df, x="Overfit_Gap", y="Rep5x5_Mean_C", hue="Family", style="Preprocessing", s=90, ax=axes[1])
    axes[1].set_title("Bias–Variance Trade-off: Overfitting Gap vs. CV C-index")
    plt.tight_layout()
    plt.savefig(figures_dir / "tuning_landscape_ablation.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Tuned model comparison + correlation
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    plot_comp = comp_df.sort_values("Rep5x5_Mean_C", ascending=True)
    yp = np.arange(len(plot_comp))
    cols = ["#2E8B57" if m == meta["selected_model"] else ("#8172B3" if m.startswith("Ensemble") else "#4C72B0") for m in plot_comp["Model"]]
    axes[0].barh(yp, plot_comp["Rep5x5_Mean_C"], xerr=plot_comp["Rep5x5_Std_C"], color=cols, edgecolor="black", capsize=3)
    axes[0].set_yticks(yp); axes[0].set_yticklabels(plot_comp["Model"], fontsize=8.5)
    axes[0].set_title("Discrimination (Higher = Better)")
    axes[0].set_xlim(max(0.54, plot_comp["Rep5x5_Mean_C"].min() - 0.05), plot_comp["Rep5x5_Mean_C"].max() + 0.045)

    axes[1].barh(yp, plot_comp["IBS_30_1470d"], color=cols, edgecolor="black")
    axes[1].axvline(0.2081, color="crimson", linestyle="--", label="KM Null (0.2081)")
    axes[1].set_yticks(yp); axes[1].set_yticklabels([""] * len(plot_comp))
    axes[1].set_title("Calibration Error / IBS (Lower = Better)"); axes[1].legend(loc="lower right")
    axes[1].set_xlim(plot_comp["IBS_30_1470d"].min() - 0.015, max(0.218, plot_comp["IBS_30_1470d"].max() + 0.008))

    snames = [c.replace(" (tuned)", "").replace("ExtraSurvivalTrees", "EST") for c in corr_df.columns]
    sns.heatmap(corr_df.values, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0.5, vmax=1.0, xticklabels=snames, yticklabels=snames, ax=axes[2])
    axes[2].set_title("OOF Risk Rank Correlation (Spearman ρ)")
    plt.tight_layout()
    plt.savefig(figures_dir / "tuned_models_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Feature importance & exact linear SHAP
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2))
    tp = perm_df.head(15).iloc[::-1]
    axes[0].barh(tp["Feature"], tp["Perm_Importance_Mean"], xerr=tp["Perm_Importance_Std"], color="#55A868", edgecolor="black", capsize=3)
    axes[0].axvline(0.0, color="black", linestyle="--")
    axes[0].set_title(f"Permutation Importance (OOF Δ C-index)\n{meta['best_single_model']}")
    axes[0].set_xlabel("Mean Drop in Validation Harrell's C-index")

    ts = shap_df.head(15).iloc[::-1]
    bcols = ["#C44E52" if c > 0 else "#4C72B0" for c in ts["CoxNet_Coef"]]
    axes[1].barh(ts["Feature"], ts["Mean_Abs_Exact_SHAP"], color=bcols, edgecolor="black")
    axes[1].set_title("Exact Linear |SHAP| Importance (CoxNet)")
    axes[1].set_xlabel(r"Mean $|\phi_j| = \mathrm{Mean}\,|\beta_j (x_{ij} - \bar{x}_j)|$")
    plt.tight_layout()
    plt.savefig(figures_dir / "interpretation_feature_importance.png", bbox_inches="tight")
    plt.close(fig)

    print(f"Saved tuning & interpretation figures to {figures_dir}")


if __name__ == "__main__":
    main()
