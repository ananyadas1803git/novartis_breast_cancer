"""Stage 01: Dataset Understanding & Exploratory Data Analysis.

Converts notebooks 01_dataset_understanding.ipynb and 02_eda.ipynb into a
reproducible, headless Python script. Produces summary tables in reports/
and figures in reports/figures/ without modifying any dataset.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lifelines import KaplanMeierFitter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config


def main() -> None:
    warnings.filterwarnings("ignore")
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 150})

    cfg = load_config(ROOT)
    raw_dir = cfg.path("raw_dir")
    reports_dir = cfg.path("reports_dir")
    figures_dir = cfg.path("figures_dir")
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(raw_dir / "train.csv")
    test = pd.read_csv(raw_dir / "test.csv")
    sample_sub = pd.read_csv(raw_dir / "sample_submission.csv")

    print("=== Raw Dataset Overview ===")
    print(f"Train shape            : {train.shape}")
    print(f"Test shape             : {test.shape}")
    print(f"Sample submission shape: {sample_sub.shape}")
    print(f"Unique train USUBJID   : {train[cfg.id_col].nunique()} (dups: {train[cfg.id_col].duplicated().sum()})")
    print(f"Unique test USUBJID    : {test[cfg.id_col].nunique()} (dups: {test[cfg.id_col].duplicated().sum()})")
    print(f"Train/test ID overlap  : {len(set(train[cfg.id_col]) & set(test[cfg.id_col]))}")

    # Day-99 landmark target definition
    cutoff = int(cfg.raw["day_cutoff"])
    surv_df = train[train["PROGRESSDAY"] > cutoff].copy()
    surv_df[cfg.duration_col] = surv_df["PROGRESSDAY"] - cutoff
    surv_df[cfg.event_col] = surv_df["PROGRESS"].astype(int)

    # Missingness summary
    feature_raw = train.drop(columns=["PROGRESS", "PROGRESSDAY"], errors="ignore")
    missing_summary = pd.DataFrame({
        "Column": feature_raw.columns,
        "Dtype": feature_raw.dtypes.astype(str).values,
        "Missing_Count": feature_raw.isna().sum().values,
        "Missing_Pct": (feature_raw.isna().mean() * 100).values,
        "Nunique": feature_raw.nunique(dropna=True).values,
    }).sort_values("Missing_Pct", ascending=False)
    missing_summary.to_csv(reports_dir / "eda_missingness_summary.csv", index=False)

    # IQR outlier counts on numeric features
    num_cols = [c for c in feature_raw.select_dtypes(include=np.number).columns if c != cfg.id_col]
    outlier_rows = []
    for col in num_cols:
        s = feature_raw[col].dropna()
        if len(s) == 0:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        cnt = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
        if cnt > 0:
            outlier_rows.append({"Feature": col, "IQR_Outliers": cnt, "Outlier_Pct": 100.0 * cnt / len(s)})
    pd.DataFrame(outlier_rows).sort_values("IQR_Outliers", ascending=False).to_csv(
        reports_dir / "eda_outlier_summary.csv", index=False
    )

    # Overall Kaplan-Meier curve
    kmf = KaplanMeierFitter().fit(surv_df[cfg.duration_col], surv_df[cfg.event_col], label="All Patients")
    eda_summary = {
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "day_cutoff": cutoff,
        "eligible_landmark_rows": len(surv_df),
        "events": int(surv_df[cfg.event_col].sum()),
        "censored": int((surv_df[cfg.event_col] == 0).sum()),
        "event_rate": float(surv_df[cfg.event_col].mean()),
        "median_km_survival_days": float(kmf.median_survival_time_),
        "raw_total_missing_cells": int(feature_raw.isna().sum().sum()),
        "raw_missing_pct": float(feature_raw.isna().sum().sum() / feature_raw.size * 100),
        "train_studytype": {int(k): int(v) for k, v in train[cfg.study_col].value_counts().sort_index().items()},
        "test_studytype": {int(k): int(v) for k, v in test[cfg.study_col].value_counts().sort_index().items()},
    }
    (reports_dir / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    # Figure: EDA overview (events, duration by event, missingness top-20, KM curve)
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.2))
    ev_counts = surv_df[cfg.event_col].value_counts().sort_index()
    axes[0, 0].bar(["Censored (0)", "Event (1)"], ev_counts.values, color=["#4C72B0", "#DD8452"], edgecolor="black", alpha=0.88)
    for i, c in enumerate(ev_counts.values):
        axes[0, 0].text(i, c + 12, f"{c} ({100*c/len(surv_df):.1f}%)", ha="center", va="bottom", fontweight="bold")
    axes[0, 0].set_title("Progression Event Distribution (Day-99 Landmark)")
    axes[0, 0].set_ylabel("Patients")
    axes[0, 0].set_ylim(0, ev_counts.max() * 1.18)

    for ev, lbl, col in [(0, "Censored (0)", "#4C72B0"), (1, "Event (1)", "#DD8452")]:
        axes[0, 1].hist(surv_df.loc[surv_df[cfg.event_col] == ev, cfg.duration_col], bins=30, alpha=0.65, label=lbl, color=col, edgecolor="white")
    axes[0, 1].set_title("Follow-up Time Distribution (TIME_AFTER_DAY99)")
    axes[0, 1].set_xlabel("Days After Day 99")
    axes[0, 1].set_ylabel("Count")
    axes[0, 1].legend()

    top_miss = missing_summary[missing_summary["Missing_Pct"] > 0].head(20)
    axes[1, 0].barh(top_miss["Column"].iloc[::-1], top_miss["Missing_Pct"].iloc[::-1], color="#8172B3", edgecolor="black", alpha=0.85)
    axes[1, 0].set_title("Top 20 Raw Features by Missingness (%)")
    axes[1, 0].set_xlabel("Missing Percentage (%)")

    kmf.plot_survival_function(ax=axes[1, 1], ci_show=True, color="#2C5F8A", linewidth=2.1)
    axes[1, 1].axhline(0.5, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1, 1].axvline(kmf.median_survival_time_, color="gray", linestyle="--", linewidth=1.0, alpha=0.7)
    axes[1, 1].set_title(f"Overall Kaplan-Meier Curve (Median = {kmf.median_survival_time_:.0f} d)")
    axes[1, 1].set_xlabel("Days After Day-99 Landmark")
    axes[1, 1].set_ylabel("Progression-Free Probability")
    axes[1, 1].set_ylim(0, 1.03)

    plt.suptitle("Exploratory Data Analysis Overview — Novartis Breast Cancer Cohort", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    out_fig = figures_dir / "eda_overview.png"
    plt.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)

    print(f"Median KM survival (post-Day 99): {kmf.median_survival_time_:.1f} days")
    print(f"Raw missing cells: {eda_summary['raw_total_missing_cells']:,} ({eda_summary['raw_missing_pct']:.2f}%)")
    print(f"Saved: {reports_dir / 'eda_summary.json'}, eda_missingness_summary.csv, eda_outlier_summary.csv, {out_fig}")


if __name__ == "__main__":
    main()
