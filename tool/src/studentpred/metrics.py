"""Evaluation metrics for the three heads, calibration diagnostics, decision curves and
student-cluster bootstrap confidence intervals."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import average_precision_score, cohen_kappa_score, f1_score, roc_auc_score

EPS = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _logistic_fit(X: np.ndarray, y: np.ndarray, offset: np.ndarray, iters: int = 100) -> np.ndarray | None:
    """Unpenalised logistic regression by damped Newton-Raphson (exact maximum likelihood, as a GLM would give).
    Returns None when it does not converge (e.g. perfect separation)."""

    def loglik(b: np.ndarray) -> float:
        eta = X @ b + offset
        return float(np.sum(y * eta - np.logaddexp(0.0, eta)))

    beta = np.zeros(X.shape[1])
    ll = loglik(beta)
    for _ in range(iters):
        mu = expit(X @ beta + offset)
        grad = X.T @ (y - mu)
        hess = (X * (mu * (1 - mu))[:, None]).T @ X
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return None
        t = 1.0
        while t > 1e-6:
            cand = beta + t * step
            ll_c = loglik(cand)
            if np.isfinite(ll_c) and ll_c >= ll - 1e-12:
                break
            t /= 2
        else:
            return None
        beta, ll = cand, ll_c
        if np.max(np.abs(t * step)) < 1e-10:
            return beta
    return None


def regression_metrics(y: np.ndarray, pred: np.ndarray, lo: np.ndarray | None = None, hi: np.ndarray | None = None) -> dict:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    err = pred - y
    out = {"n": int(len(y)), "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2)))}
    var = float(np.var(y))
    out["r2"] = float(1 - np.mean(err ** 2) / var) if var > 0 else float("nan")
    if lo is not None and hi is not None:
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        out["coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        out["mean_width"] = float(np.mean(hi - lo))
    return out


GRADE_RULES = ("argmax", "median", "expected")


def summarise_grades(proba: np.ndarray, rule: str = "argmax") -> np.ndarray:
    """One predicted grade per row from grade probabilities. argmax = most likely grade (maximises exact hits);
    median = first grade whose cumulative probability reaches 0.5; expected = probability-weighted mean grade, rounded."""
    P = np.asarray(proba, float)
    if rule == "argmax":
        return P.argmax(1)
    if rule == "median":
        return (np.cumsum(P, 1) >= 0.5).argmax(1)
    if rule == "expected":
        return np.clip(np.rint(P @ np.arange(P.shape[1])), 0, P.shape[1] - 1).astype(int)
    raise ValueError(f"unknown grade summary rule {rule!r}")


def ordinal_metrics(y: np.ndarray, proba: np.ndarray, rule: str = "argmax") -> dict:
    y = np.asarray(y, int)
    k = proba.shape[1]
    pred = summarise_grades(proba, rule)
    onehot = np.eye(k)[y]
    labels = list(range(k))
    present = sorted(set(y.tolist()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        qwk = cohen_kappa_score(y, pred, weights="quadratic", labels=labels) if len(set(y)) > 1 else float("nan")
        macro_f1 = f1_score(y, pred, labels=present, average="macro", zero_division=0)
    return {"n": int(len(y)), "qwk": float(qwk), "macro_f1": float(macro_f1),
            "accuracy": float(np.mean(pred == y)), "within_one": float(np.mean(np.abs(pred - y) <= 1)),
            "brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
            "log_loss": float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], EPS, 1)))),
            "mean_abs_grade_error": float(np.mean(np.abs(pred - y)))}


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Calibration-in-the-large (intercept with logit(p) as offset) and calibration slope."""
    y = np.asarray(y, float)
    lp = _logit(np.asarray(p, float))
    if len(np.unique(y)) < 2:
        return float("nan"), float("nan")
    n = len(y)
    slope_fit = _logistic_fit(np.column_stack([np.ones(n), lp]), y, np.zeros(n))
    int_fit = _logistic_fit(np.ones((n, 1)), y, lp)
    return (float(int_fit[0]) if int_fit is not None else float("nan"),
            float(slope_fit[1]) if slope_fit is not None else float("nan"))


def capacity_flags(p: np.ndarray, capacity_for: Callable[[int], int], cohorts: np.ndarray | None = None) -> np.ndarray:
    """Boolean mask of the capacity-limited list: the top capacity_for(n) scores within each cohort (e.g. each term),
    the same rule the dashboard uses to build its review list."""
    p = np.asarray(p, float)
    flags = np.zeros(len(p), bool)
    keys = np.zeros(len(p), int) if cohorts is None else np.asarray(cohorts)
    for idx in pd.Series(np.arange(len(p))).groupby(keys).indices.values():
        k = int(min(capacity_for(len(idx)), len(idx)))
        if k:
            flags[idx[np.argsort(-p[idx], kind="stable")[:k]]] = True
    return flags


def binary_metrics(y: np.ndarray, p: np.ndarray, capacity: int | None = None, capacity_for: Callable[[int], int] | None = None,
                   cohorts: np.ndarray | None = None, threshold: float | None = None) -> dict:
    """`capacity` = one list for all rows; `capacity_for` + `cohorts` = one list per cohort (term), as on the dashboard."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    out: dict = {"n": int(len(y)), "events": int(y.sum()), "base_rate": float(y.mean()) if len(y) else float("nan")}
    if len(np.unique(y)) > 1:
        out["pr_auc"] = float(average_precision_score(y, p))
        out["roc_auc"] = float(roc_auc_score(y, p))
    else:
        out["pr_auc"] = out["roc_auc"] = float("nan")
    out["brier"] = float(np.mean((p - y) ** 2))
    out["calibration_intercept"], out["calibration_slope"] = calibration_intercept_slope(y, p)
    out["ece"] = expected_calibration_error(y, p)
    if capacity_for is None and capacity:
        k = int(min(capacity, len(y)))
        capacity_for = lambda n, k=k: k  # noqa: E731
    if capacity_for is not None and len(y):
        flag = capacity_flags(p, capacity_for, cohorts)
        k = int(flag.sum())
        tp = float(y[flag].sum())
        out["capacity"] = k
        out["precision_at_capacity"] = float(tp / k) if k else float("nan")
        out["recall_at_capacity"] = float(tp / y.sum()) if y.sum() else float("nan")
    if threshold is not None and len(y):
        flag_t = p >= threshold
        w = threshold / (1 - threshold)
        out["net_benefit_at_threshold"] = float(np.sum(flag_t & (y == 1)) / len(y) - np.sum(flag_t & (y == 0)) / len(y) * w)
        out["threshold"] = float(threshold)
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def calibration_curve(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    if not len(y):
        return []
    qs = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(qs[1:-1], p, side="right"), 0, max(0, len(qs) - 2))
    rows = []
    for b in np.unique(idx):
        m = idx == b
        rows.append({"mean_predicted": float(p[m].mean()), "observed_rate": float(y[m].mean()), "n": int(m.sum())})
    return rows


def decision_curve(y: np.ndarray, p: np.ndarray, thresholds: np.ndarray | None = None) -> list[dict]:
    y, p = np.asarray(y, float), np.asarray(p, float)
    thresholds = thresholds if thresholds is not None else np.round(np.arange(0.05, 0.61, 0.05), 2)
    n = len(y)
    prev = y.mean() if n else 0.0
    rows = []
    for t in thresholds:
        flag = p >= t
        tp = float(np.sum(flag & (y == 1)))
        fp = float(np.sum(flag & (y == 0)))
        w = t / (1 - t)
        rows.append({"threshold": float(t), "net_benefit_model": tp / n - fp / n * w if n else float("nan"),
                     "net_benefit_treat_all": prev - (1 - prev) * w, "net_benefit_treat_none": 0.0,
                     "flagged": int(flag.sum())})
    return rows


def bootstrap_ci(df: pd.DataFrame, fn: Callable[[pd.DataFrame], dict], keys: list[str], cluster: str = "student_id",
                 resamples: int = 200, seed: int = 0, alpha: float = 0.05) -> dict[str, list[float]]:
    """Percentile CIs from resampling *students* (clusters), so repeated enrollments stay together."""
    if resamples <= 0 or not len(df):
        return {}
    rng = np.random.default_rng(seed)
    groups = df.groupby(cluster).indices
    ids = np.array(list(groups.keys()))
    vals: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(resamples):
        pick = rng.choice(ids, size=len(ids), replace=True)
        rows = np.concatenate([groups[i] for i in pick])
        try:
            m = fn(df.iloc[rows])
        except Exception:
            continue
        for k in keys:
            v = m.get(k)
            if v is not None and np.isfinite(v):
                vals[k].append(float(v))
    return {k: [float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))]
            for k, v in vals.items() if len(v) >= max(20, resamples // 4)}
