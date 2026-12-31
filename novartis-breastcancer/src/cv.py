"""Stratified, patient-grouped cross-validation split generators."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def make_stratified_group_splits(
    X: pd.DataFrame,
    y_event: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return a single StratifiedGroupKFold split (zero patient overlap)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    splits = list(cv.split(X, y_event, groups=groups))
    for k, (tr_idx, va_idx) in enumerate(splits, start=1):
        assert set(groups.iloc[tr_idx]).isdisjoint(set(groups.iloc[va_idx])), f"Patient leakage in fold {k}!"
    return splits


def make_repeated_stratified_group_splits(
    X: pd.DataFrame,
    y_event: pd.Series,
    groups: pd.Series,
    n_splits: int = 5,
    n_repeats: int = 5,
    base_seed: int = 42,
) -> list[tuple[int, int, np.ndarray, np.ndarray]]:
    """Return Repeated StratifiedGroupKFold splits as (repeat, fold, tr_idx, va_idx)."""
    all_splits: list[tuple[int, int, np.ndarray, np.ndarray]] = []
    for rep in range(1, n_repeats + 1):
        # Deterministic per-repeat seed; first repeat matches single 5-fold CV exactly
        seed = base_seed if rep == 1 else base_seed + rep * 100
        splits = make_stratified_group_splits(X, y_event, groups, n_splits=n_splits, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
            all_splits.append((rep, fold, tr_idx, va_idx))
    return all_splits


def save_folds_csv(
    ids: pd.Series,
    splits: list[tuple[np.ndarray, np.ndarray]],
    output_path: Path,
    id_col: str = "USUBJID",
) -> pd.DataFrame:
    """Persist fold assignments to artifacts/folds.csv."""
    folds = np.zeros(len(ids), dtype=int)
    for fold_num, (_, va_idx) in enumerate(splits, start=1):
        folds[va_idx] = fold_num
    assert (folds > 0).all(), "Some observations were not assigned to any fold!"
    df = pd.DataFrame({id_col: ids.to_numpy(), "fold": folds})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df
