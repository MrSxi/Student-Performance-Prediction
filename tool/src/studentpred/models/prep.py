"""Preprocessing fitted on TRAINING rows only, plus the GBDT backend factory."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

Z_CLIP = 10.0  # standardised linear inputs are clipped to +/- this many training SDs (guards against term shift)


class TabularPrep:
    """Numeric + categorical preprocessing. `fit` sees only training rows.

    * linear(): median imputation + missing indicators + standardisation (clipped to +/- Z_CLIP; near-constant
      columns centred only) + one-hot (unknown category -> all zeros)
    * tree():   raw numerics (NaN kept) + pandas Categorical with the training categories (unknown -> NaN)
    Columns that are entirely missing in training are dropped (e.g. LMS features at week 0).
    """

    def __init__(self, numeric: list[str], categorical: list[str]):
        self.numeric_in = list(numeric)
        self.categorical = list(categorical)

    def fit(self, df: pd.DataFrame) -> TabularPrep:
        num = df[self.numeric_in].apply(pd.to_numeric, errors="coerce")
        self.numeric = [c for c in self.numeric_in if num[c].notna().any()]
        num = num[self.numeric]
        # heavy-tailed activity counts are log-scaled for the linear models only (trees are scale-invariant)
        self.log_cols = [c for c in self.numeric if c.startswith("lms_") and not c.endswith(("_pct", "_frac", "_trend"))
                         and num[c].min() >= 0]
        self.medians = num.median()
        self.missing_cols = [c for c in self.numeric if num[c].isna().any()]
        filled = self._log(num).fillna(self._log(num).median())
        self.lin_medians = self._log(num).median()
        self.means = filled.mean()
        # near-constant columns (std at floating-point noise level) are centred but not scaled; otherwise a value
        # that is constant in training but varies in a later term (e.g. course history in the first data year)
        # would be divided by ~1e-17 and saturate the linear models
        stds = filled.std(ddof=0)
        self.stds = stds.where(stds > 1e-9 * np.maximum(1.0, filled.abs().max()), 1.0)
        self.ranges = {c: (float(num[c].min()), float(num[c].max())) for c in self.numeric}
        self.categories = {c: sorted(df[c].astype(str).unique().tolist()) for c in self.categorical}
        return self

    @property
    def input_columns(self) -> list[str]:
        return self.numeric + self.categorical

    def _log(self, num: pd.DataFrame) -> pd.DataFrame:
        out = num.copy()
        for c in getattr(self, "log_cols", []):
            out[c] = np.log1p(out[c].clip(lower=0))
        return out

    def linear(self, df: pd.DataFrame) -> np.ndarray:
        num = df.reindex(columns=self.numeric).apply(pd.to_numeric, errors="coerce")
        miss = num[self.missing_cols].isna().astype(float).values if self.missing_cols else np.zeros((len(df), 0))
        z = ((self._log(num).fillna(self.lin_medians) - self.means) / self.stds).clip(-Z_CLIP, Z_CLIP).values
        blocks = [z, miss]
        for c in self.categorical:
            vals = df[c].astype(str).values if c in df.columns else np.array([""] * len(df))
            blocks.append((vals[:, None] == np.array(self.categories[c])[None, :]).astype(float))
        return np.hstack(blocks)

    def linear_names(self) -> list[str]:
        names = list(self.numeric) + [f"{c}__missing" for c in self.missing_cols]
        for c in self.categorical:
            names += [f"{c}={v}" for v in self.categories[c]]
        return names

    def linear_source(self) -> list[str]:
        """Original feature behind each linear column (for grouping explanations)."""
        src = list(self.numeric) + list(self.missing_cols)
        for c in self.categorical:
            src += [c] * len(self.categories[c])
        return src

    def tree(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.reindex(columns=self.numeric).apply(pd.to_numeric, errors="coerce").astype(float)
        for c in self.categorical:
            vals = df[c].astype(str) if c in df.columns else pd.Series([""] * len(df), index=df.index)
            out[c] = pd.Categorical(vals.where(vals.isin(self.categories[c])), categories=self.categories[c])
        return out


def gbdt_backend(requested: str = "auto") -> str:
    if requested in ("auto", "lightgbm"):
        try:
            import lightgbm  # noqa: F401
            return "lightgbm"
        except ImportError:
            if requested == "lightgbm":
                raise
    return "sklearn_hgb"


# Direction of each feature's effect on the RISK of a poor outcome, where it is defensible to fix it in advance
# (deck slide 11 notes): +1 = risk may only rise as the feature rises, -1 = only fall. Other features are free.
RISK_MONOTONE = {
    "cw_score_mean": -1, "cw_score_on_due": -1, "cw_score_min": -1, "cw_score_last": -1, "att_rate": -1, "att_rate_last2w": -1,
    "prior_cgpa": -1, "prior_grade_frac": -1, "admission_score": -1, "cw_n_missing": 1, "prior_fail_rate": 1,
    "cw_score_on_due_min": -1, "cw_n_missing_sum": 1,
    # richer weekly features: longer silence, more late work and a lower standing among classmates can only raise risk
    "lms_days_since_active": 1, "lms_inactive_weeks_end": 1, "cw_frac_late": 1, "cw_score_on_due_pct": -1,
}


def monotone_vector(columns: list[str], outcome_is_risk: bool) -> list[int]:
    """Constraint per tree input column: risk heads use RISK_MONOTONE, grade/GPA/score heads the opposite sign."""
    sign = 1 if outcome_is_risk else -1
    # released assessment scores (asm_mean_*, asm_first_score) are treated like the other score features: risk can only fall
    return [sign * RISK_MONOTONE.get(c, -1 if c.startswith("asm_mean_") or c == "asm_first_score" else 0) for c in columns]


def make_gbdt(task: str, backend: str, seed: int, params: dict | None = None, quantile: float | None = None,
              balanced: bool = False, monotone: list[int] | None = None):
    p: dict[str, Any] = {"n_estimators": 300, "learning_rate": 0.05, "num_leaves": 15, "min_child_samples": 40}
    p.update(params or {})
    mono = monotone if monotone and any(monotone) else None
    if backend == "lightgbm":
        import lightgbm as lgb
        common: dict[str, Any] = dict(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
                      min_child_samples=p["min_child_samples"], subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                      reg_lambda=1.0, random_state=seed, verbose=-1, n_jobs=4)
        if mono:
            common["monotone_constraints"] = mono
            common["monotone_constraints_method"] = "advanced"
        if task == "quantile":
            return lgb.LGBMRegressor(objective="quantile", alpha=quantile, **common)
        if task == "regression":
            return lgb.LGBMRegressor(objective="regression", **common)
        return lgb.LGBMClassifier(objective="binary", class_weight="balanced" if balanced else None, **common)
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    common_hgb: dict[str, Any] = dict(max_iter=p["n_estimators"], learning_rate=p["learning_rate"], max_leaf_nodes=p["num_leaves"],
                  min_samples_leaf=p["min_child_samples"], l2_regularization=1.0, categorical_features="from_dtype",
                  early_stopping=False, random_state=seed)
    if mono:
        common_hgb["monotonic_cst"] = mono
    if task == "quantile":
        return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **common_hgb)
    if task == "regression":
        return HistGradientBoostingRegressor(loss="squared_error", **common_hgb)
    return HistGradientBoostingClassifier(class_weight="balanced" if balanced else None, **common_hgb)


GBDT_GRID = [
    {"n_estimators": 150, "num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 40},
    {"n_estimators": 300, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 40},
    {"n_estimators": 500, "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 60},
]
