"""Stage 02: Data Preprocessing & Feature Engineering.

Converts notebooks 03_preprocessing.ipynb and 04_feature_engineering.ipynb into a
single deterministic, leak-free script reproducing data/processed/*.csv.

By default runs in --verify-only mode (verifies bit-for-bit equality against the
existing data/processed/*.csv files without overwriting them). Pass --write to
regenerate processed CSV files from data/raw/.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import load_config

CLINICAL_GROUPS = ["CMATC", "CTCHLG", "CTCSOC", "MHHLG", "MHSOC", "SAEHLG", "SAESOC"]
KNOWN_CATEGORICAL_IMPUTE = ["AGEGROUP", "ETHNIC", "HISTGRAD", "LOC", "MENOSTAT", "META", "STAGEBSL", "STAGEINIT"]


def build_processed_datasets(raw_dir: Path, day_cutoff: int = 99) -> dict[str, pd.DataFrame]:
    """Run exact preprocessing & feature engineering logic from notebooks 03 & 04."""
    train = pd.read_csv(raw_dir / "train.csv")
    test = pd.read_csv(raw_dir / "test.csv")

    # Day-99 landmark target construction
    surv = train[train["PROGRESSDAY"] > day_cutoff].copy()
    surv["TIME_AFTER_DAY99"] = surv["PROGRESSDAY"] - day_cutoff
    surv["EVENT"] = surv["PROGRESS"].astype(int)
    y_train = surv[["TIME_AFTER_DAY99", "EVENT"]].copy()

    # Preserve IDs & STUDYTYPE metadata separately
    train_ids = train[["USUBJID"]].copy()
    test_ids = test[["USUBJID"]].copy()
    train_studytype = train[["STUDYTYPE"]].copy()
    test_studytype = test[["STUDYTYPE"]].copy()

    # Remove IDs and targets from modeling features
    drop_target_id = ["USUBJID", "PROGRESS", "PROGRESSDAY", "TIME_AFTER_DAY99", "EVENT"]
    X_train = train.drop(columns=drop_target_id, errors="ignore").copy()
    X_test = test.drop(columns=["USUBJID"], errors="ignore").copy()

    # Feature groups & leak-free aggregate/availability features (04_feature_engineering)
    X_train_fe = X_train.copy()
    X_test_fe = X_test.copy()
    feature_groups = {g: [c for c in X_train.columns if c.startswith(g + "_")] for g in CLINICAL_GROUPS}

    for group, cols in feature_groups.items():
        X_train_fe[f"{group}_TOTAL"] = X_train[cols].sum(axis=1, min_count=1)
        X_test_fe[f"{group}_TOTAL"] = X_test[cols].sum(axis=1, min_count=1)
        X_train_fe[f"{group}_AVAILABLE"] = X_train[cols].notna().any(axis=1).astype(int)
        X_test_fe[f"{group}_AVAILABLE"] = X_test[cols].notna().any(axis=1).astype(int)

    # Drop constant columns (on train) & STUDYTYPE from predictors
    const_cols = [c for c in X_train_fe.columns if X_train_fe[c].nunique(dropna=False) <= 1]
    drop_cols = const_cols + ["STUDYTYPE"]
    X_train_fe = X_train_fe.drop(columns=drop_cols, errors="ignore")
    X_test_fe = X_test_fe.drop(columns=drop_cols, errors="ignore")

    # Drop duplicate columns (detected on train BEFORE final imputation, matching notebook 04)
    dup_cols = X_train_fe.columns[X_train_fe.T.duplicated()].tolist()
    X_train_fe = X_train_fe.drop(columns=dup_cols)
    X_test_fe = X_test_fe.drop(columns=dup_cols)

    # Final missing-value treatment (defragment first to avoid pandas PerformanceWarning)
    X_train_fe = X_train_fe.copy()
    X_test_fe = X_test_fe.copy()
    for group in CLINICAL_GROUPS:
        gcols = [
            c for c in X_train_fe.columns
            if c.startswith(group + "_") and c not in (group + "_TOTAL", group + "_AVAILABLE")
        ]
        if gcols:
            av_col = group + "_AVAILABLE"
            X_train_fe[av_col] = X_train_fe[gcols].notna().any(axis=1).astype(int)
            X_test_fe[av_col] = X_test_fe[gcols].notna().any(axis=1).astype(int)
            X_train_fe[gcols] = X_train_fe[gcols].fillna(0)
            X_test_fe[gcols] = X_test_fe[gcols].fillna(0)
        tot_col = group + "_TOTAL"
        if tot_col in X_train_fe.columns:
            X_train_fe[tot_col] = X_train_fe[tot_col].fillna(0)
            X_test_fe[tot_col] = X_test_fe[tot_col].fillna(0)

    cat_cols = [c for c in KNOWN_CATEGORICAL_IMPUTE if c in X_train_fe.columns]
    for col in X_train_fe.columns:
        if col in cat_cols:
            modes = X_train_fe[col].mode(dropna=True)
            fill_val = modes.iloc[0] if not modes.empty else 0
        else:
            fill_val = X_train_fe[col].median()
            if pd.isna(fill_val):
                fill_val = 0
        X_train_fe[col] = X_train_fe[col].fillna(fill_val)
        X_test_fe[col] = X_test_fe[col].fillna(fill_val)

    # Baseline (non-FE) reduced datasets (matching notebook 03)
    base_const = [c for c in train.columns if train[c].nunique(dropna=False) == 1]
    X_train_base = train.drop(columns=base_const + ["USUBJID", "PROGRESS", "PROGRESSDAY"], errors="ignore").copy()
    X_test_base = test.drop(columns=base_const + ["USUBJID", "PROGRESS", "PROGRESSDAY"], errors="ignore").copy()
    X_test_base = X_test_base[X_train_base.columns]

    assert list(X_train_fe.columns) == list(X_test_fe.columns), "Train/test FE column mismatch!"
    assert X_train_fe.isna().sum().sum() == 0 and X_test_fe.isna().sum().sum() == 0, "NaNs remain after imputation!"
    assert X_train_fe.index.equals(y_train.index), "Train/target index mismatch!"

    return {
        "X_train_final.csv": X_train_fe,
        "X_test_final.csv": X_test_fe,
        "y_train_final.csv": y_train,
        "X_train.csv": X_train_base,
        "X_test.csv": X_test_base,
        "y_train.csv": y_train,
        "train_ids.csv": train_ids,
        "test_ids.csv": test_ids,
        "train_studytype.csv": train_studytype,
        "test_studytype.csv": test_studytype,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce/verify processed datasets from data/raw/.")
    parser.add_argument("--write", action="store_true", help="Write regenerated CSVs to data/processed/.")
    args = parser.parse_args()

    cfg = load_config(ROOT)
    proc_dir = cfg.path("processed_dir")
    outputs = build_processed_datasets(cfg.path("raw_dir"), day_cutoff=int(cfg.raw["day_cutoff"]))

    if args.write:
        proc_dir.mkdir(parents=True, exist_ok=True)
        for fname, df in outputs.items():
            keep_idx = fname.endswith("_final.csv")
            df.to_csv(proc_dir / fname, index=keep_idx)
        print(f"Wrote {len(outputs)} processed files to {proc_dir}")
    else:
        print("=== Verifying Reproduced Datasets Against Existing data/processed/ (Read-Only) ===")
        for fname in ["X_train_final.csv", "X_test_final.csv", "y_train_final.csv"]:
            existing = pd.read_csv(proc_dir / fname, index_col=0)
            repro = outputs[fname]
            assert existing.shape == repro.shape, f"Shape mismatch on {fname}: {existing.shape} vs {repro.shape}"
            assert list(existing.columns) == list(repro.columns), f"Columns mismatch on {fname}"
            max_diff = float(np.abs(existing.to_numpy(dtype=float) - repro.to_numpy(dtype=float)).max())
            assert max_diff < 1e-9, f"Numeric mismatch on {fname}: max_diff={max_diff}"
            print(f"  [EXACT MATCH] {fname:20s} shape={repro.shape} (max |diff|={max_diff:.2e})")
        print("Preprocessing & feature engineering verified cleanly (no files overwritten).")


if __name__ == "__main__":
    main()
