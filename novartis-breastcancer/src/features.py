"""Feature loading, survival-target preparation, and leakage audit utilities."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sksurv.util import Surv

from .config import ProjectConfig


@dataclass
class SurvivalDataset:
    X_train: pd.DataFrame
    y_time: pd.Series
    y_event: pd.Series
    y_struct: np.ndarray
    train_ids: pd.Series
    train_studytype: pd.Series
    test_studytype: pd.Series


def load_training_dataset(cfg: ProjectConfig) -> SurvivalDataset:
    """Load processed training features, survival targets, and metadata (read-only)."""
    proc = cfg.path("processed_dir")
    X_raw = pd.read_csv(proc / "X_train_final.csv", index_col=0).reset_index(drop=True)
    y_raw = pd.read_csv(proc / "y_train_final.csv", index_col=0).reset_index(drop=True)
    ids = pd.read_csv(proc / "train_ids.csv")[cfg.id_col].reset_index(drop=True)
    st_tr = pd.read_csv(proc / "train_studytype.csv")[cfg.study_col].reset_index(drop=True)
    st_te = pd.read_csv(proc / "test_studytype.csv")[cfg.study_col].reset_index(drop=True)

    # Leakage guard
    leaked = [c for c in cfg.forbidden_features if c in X_raw.columns]
    if leaked:
        raise ValueError(f"Leakage-prone/ID columns present in X_train_final: {leaked}")
    assert len(X_raw) == len(y_raw) == len(ids) == len(st_tr), "Row count mismatch!"
    assert X_raw.isna().sum().sum() == 0, "Unexpected NaNs in X_train_final!"

    y_time = y_raw[cfg.duration_col].astype(float)
    y_event = y_raw[cfg.event_col].astype(int)
    assert (y_time > 0).all() and np.isfinite(y_time).all(), "Invalid survival durations!"
    assert set(y_event.unique()).issubset({0, 1}), f"Invalid event values: {y_event.unique()}"

    y_struct = Surv.from_arrays(event=y_event.astype(bool), time=y_time.to_numpy())
    return SurvivalDataset(
        X_train=X_raw,
        y_time=y_time,
        y_event=y_event,
        y_struct=y_struct,
        train_ids=ids,
        train_studytype=st_tr,
        test_studytype=st_te,
    )


def load_test_features(cfg: ProjectConfig, expected_columns: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load processed test features strictly for final inference after model selection."""
    proc = cfg.path("processed_dir")
    X_test = pd.read_csv(proc / "X_test_final.csv", index_col=0).reset_index(drop=True)
    test_ids = pd.read_csv(proc / "test_ids.csv")[cfg.id_col].reset_index(drop=True)
    st_te = pd.read_csv(proc / "test_studytype.csv")[cfg.study_col].reset_index(drop=True)
    assert len(X_test) == len(test_ids) == len(st_te), "Test row mismatch!"
    assert X_test.isna().sum().sum() == 0, "Unexpected NaNs in X_test_final!"
    if expected_columns is not None:
        assert list(X_test.columns) == list(expected_columns), "Train/test feature column mismatch!"
    return X_test, test_ids, st_te


def audit_feature_matrix(X: pd.DataFrame) -> dict[str, object]:
    """Summarize constant, duplicate, sparse, and collinear columns in X."""
    const_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X_nc = X.drop(columns=const_cols)
    dup_cols = X_nc.columns[X_nc.T.duplicated()].tolist()
    corr = X_nc.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    n_high_corr = int((upper >= 0.95).sum().sum())
    n_sparse = int(sum((X_nc[c] != X_nc[c].mode().iloc[0]).sum() <= 5 for c in X_nc.columns))
    rank = int(np.linalg.matrix_rank(X_nc.to_numpy(dtype=float)))
    return {
        "n_features": X.shape[1],
        "const_cols": const_cols,
        "dup_cols": dup_cols,
        "n_high_corr_ge_095": n_high_corr,
        "n_sparse_le_5": n_sparse,
        "matrix_rank": rank,
        "rank_deficiency": X_nc.shape[1] - rank,
    }
