"""Leak-free survival feature preprocessing transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class SurvivalFeaturePreprocessor(BaseEstimator, TransformerMixin):
    """Fold-safe preprocessor learned strictly on the training split.

    Steps:
      1. Drop constant (zero-variance) columns.
      2. Drop exact duplicate columns.
      3. Optionally drop low-prevalence binary/rare columns (min_nonmode_count).
      4. Optionally collapse rare categorical levels (< min_cat_count) into sentinel -1.
      5. One-hot encode nominal/special-coded categorical columns (drop='first', handle_unknown='ignore').
      6. Drop collinear features above Pearson |r| >= max_corr (optional, greedy).
      7. Drop any zero-variance columns introduced after encoding.
      8. Optionally apply StandardScaler (recommended for penalized linear Cox models).
    """

    def __init__(
        self,
        categorical_cols: list[str] | None = None,
        scale: bool = False,
        min_cat_count: int = 0,
        min_nonmode_count: int = 0,
        max_corr: float | None = None,
    ) -> None:
        self.categorical_cols = list(categorical_cols) if categorical_cols is not None else []
        self.scale = scale
        self.min_cat_count = min_cat_count
        self.min_nonmode_count = min_nonmode_count
        self.max_corr = max_corr

    def _collapse_categories_fit(self, X_df: pd.DataFrame) -> None:
        self.kept_categories_: dict[str, set] = {}
        if self.min_cat_count <= 0:
            return
        for col in self.ohe_cols_:
            vc = X_df[col].value_counts()
            self.kept_categories_[col] = set(vc[vc >= self.min_cat_count].index.tolist())

    def _collapse_categories_apply(self, X_df: pd.DataFrame) -> pd.DataFrame:
        if not self.kept_categories_:
            return X_df
        out = X_df.copy()
        for col, kept in self.kept_categories_.items():
            out[col] = out[col].where(out[col].isin(kept), other=-1.0)
        return out

    def fit(self, X: pd.DataFrame, y=None) -> "SurvivalFeaturePreprocessor":
        X_work = X.copy()
        self.const_cols_ = [c for c in X_work.columns if X_work[c].nunique(dropna=False) <= 1]
        X_nc = X_work.drop(columns=self.const_cols_)

        self.dup_cols_ = X_nc.columns[X_nc.T.duplicated()].tolist()
        X_clean = X_nc.drop(columns=self.dup_cols_)

        self.ohe_cols_ = [c for c in self.categorical_cols if c in X_clean.columns]
        self.num_cols_ = [c for c in X_clean.columns if c not in self.ohe_cols_]

        # Optional rare-numeric / ultra-sparse indicator pruning (never touches ohe_cols_)
        self.sparse_drop_cols_: list[str] = []
        if self.min_nonmode_count > 0:
            for col in self.num_cols_:
                mode_val = X_clean[col].mode(dropna=True).iloc[0]
                if int((X_clean[col] != mode_val).sum()) < self.min_nonmode_count:
                    self.sparse_drop_cols_.append(col)
            self.num_cols_ = [c for c in self.num_cols_ if c not in self.sparse_drop_cols_]

        # Optional rare-category collapsing before OHE
        self._collapse_categories_fit(X_clean)
        X_cat_ready = self._collapse_categories_apply(X_clean)

        if self.ohe_cols_:
            self.encoder_ = OneHotEncoder(
                drop="first",
                handle_unknown="ignore",
                sparse_output=False,
                dtype=float,
            )
            ohe_arr = self.encoder_.fit_transform(X_cat_ready[self.ohe_cols_])
            self.ohe_feature_names_ = list(self.encoder_.get_feature_names_out(self.ohe_cols_))
            ohe_df = pd.DataFrame(ohe_arr, index=X_clean.index, columns=self.ohe_feature_names_)
            X_out = pd.concat([X_clean[self.num_cols_].astype(float), ohe_df], axis=1)
        else:
            self.encoder_ = None
            self.ohe_feature_names_ = []
            X_out = X_clean[self.num_cols_].astype(float)

        # Remove zero-variance columns post-encoding
        self.post_const_cols_ = [c for c in X_out.columns if X_out[c].nunique(dropna=False) <= 1]
        if self.post_const_cols_:
            X_out = X_out.drop(columns=self.post_const_cols_)

        # Optional greedy collinearity pruning
        self.corr_drop_cols_: list[str] = []
        if self.max_corr is not None and X_out.shape[1] > 1:
            corr = X_out.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            self.corr_drop_cols_ = [col for col in upper.columns if (upper[col] >= self.max_corr).any()]
            if self.corr_drop_cols_:
                X_out = X_out.drop(columns=self.corr_drop_cols_)

        self.feature_names_ = list(X_out.columns)

        if self.scale:
            self.scaler_ = StandardScaler()
            self.scaler_.fit(X_out)
        else:
            self.scaler_ = None
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X_work = X.copy()
        drop_pre = self.const_cols_ + self.dup_cols_ + self.sparse_drop_cols_
        X_clean = X_work.drop(columns=drop_pre, errors="ignore")
        X_cat_ready = self._collapse_categories_apply(X_clean)

        if self.encoder_ is not None:
            ohe_arr = self.encoder_.transform(X_cat_ready[self.ohe_cols_])
            ohe_df = pd.DataFrame(ohe_arr, index=X_clean.index, columns=self.ohe_feature_names_)
            X_out = pd.concat([X_clean[self.num_cols_].astype(float), ohe_df], axis=1)
        else:
            X_out = X_clean[self.num_cols_].astype(float)

        drop_post = self.post_const_cols_ + self.corr_drop_cols_
        if drop_post:
            X_out = X_out.drop(columns=drop_post, errors="ignore")

        X_out = X_out[self.feature_names_]
        if self.scaler_ is not None:
            scaled = self.scaler_.transform(X_out)
            X_out = pd.DataFrame(scaled, index=X_out.index, columns=self.feature_names_)
        return X_out
