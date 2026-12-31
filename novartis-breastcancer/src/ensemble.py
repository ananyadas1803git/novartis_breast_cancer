"""Risk-score standardization and survival ensemble blending utilities."""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata


def zscore(scores: np.ndarray) -> np.ndarray:
    """Standardize a 1D risk vector to mean 0 and std 1."""
    arr = np.asarray(scores, dtype=float)
    std = float(arr.std())
    return (arr - float(arr.mean())) / (std if std > 1e-12 else 1.0)


def percentile_rank(scores: np.ndarray) -> np.ndarray:
    """Convert risk scores to percentile ranks in (0, 1]."""
    arr = np.asarray(scores, dtype=float)
    return rankdata(arr, method="average") / len(arr)


def blend_risk_scores(
    score_dict: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
    method: str = "zscore",
) -> np.ndarray:
    """Blend heterogeneous survival model risk scores (higher = higher risk)."""
    names = list(score_dict.keys())
    if weights is None:
        w = np.full(len(names), 1.0 / len(names), dtype=float)
    else:
        w = np.array([weights[k] for k in names], dtype=float)
        w = w / w.sum()

    transform = zscore if method == "zscore" else percentile_rank
    blended = np.zeros_like(np.asarray(next(iter(score_dict.values())), dtype=float))
    for weight, name in zip(w, names):
        blended += weight * transform(score_dict[name])
    return blended
