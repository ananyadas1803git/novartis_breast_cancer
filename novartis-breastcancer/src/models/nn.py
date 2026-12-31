"""Notes on neural survival models (intentionally excluded at this cohort size).

Why DeepSurv / DeepHit are NOT implemented for the current Novartis cohort:
  - Sample size: n = 1,146 unique patients (606 progression events) across 243 sparse,
    collinear tabular features (~2.4 events per feature).
  - Under this low events-per-variable regime, deep neural networks have substantially
    higher overfitting variance, sensitivity to architecture/LR tuning, and lower
    interpretability than strongly regularized linear survival models (CoxPH / CoxNet)
    and regularized survival tree ensembles (RSF, ExtraSurvivalTrees, GBSA).
  - Furthermore, PyTorch / pycox are not part of the core lightweight environment.

Revisit neural survival models only if multi-study pooled cohorts (e.g., n >= 5,000+
events) or high-dimensional multimodal features (pathology/genomics) become available.
"""
