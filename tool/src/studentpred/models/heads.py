"""Task heads with the B0 / B1 / C1 model ladder.

Regression (GPA or score proxy): B0 explicit rule, B1 elastic net, C1 GBDT quantile regression;
    intervals: split-conformal residuals (B0, B1) and conformalized quantile regression (C1), all fitted
    on the separate calibration term.
Ordinal (letter grade / proxy scale): B0 course-history distribution, B1 proportional-odds logistic
    (implemented here), C1 cumulative-binary GBDTs (Frank & Hall) with a monotone projection.
    Sparse-data fallback: if any grade has too few training examples, a letter scale is modelled on
    5 bands (A, B, C, D, F) and expanded back with training within-band frequencies (flagged).
Risk (binary): B0 historical event rate in bins of one transparent driver, B1 L2 logistic, C1 GBDT;
    B1/C1 use class weights in training and are recalibrated (Platt or isotonic) on the calibration term.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import ElasticNetCV, LogisticRegression
from sklearn.metrics import average_precision_score

from ..splits import grouped_folds
from .prep import GBDT_GRID, TabularPrep, make_gbdt, monotone_vector

MODEL_LABELS = {"B0": "B0 baseline", "B1": "B1 interpretable", "C1": "C1 gradient boosting"}


# ----------------------------------------------------------------------------- helpers
def _conformal_q(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the k-th smallest score with k = ceil((n + 1)(1 - alpha))."""
    n = len(scores)
    if n == 0:
        return float("nan")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return float("inf")
    return float(np.sort(np.asarray(scores, float))[k - 1])


def _tune_gbdt(task: str, X: pd.DataFrame, y: np.ndarray, groups: pd.Series, backend: str, seed: int, tuning: str,
               quantile: float | None = None, balanced: bool = False, monotone: list[int] | None = None) -> dict:
    """Pick one of three GBDT settings by student-grouped CV, fitted exactly as the final model will be
    (same class weighting and monotone constraints)."""
    if tuning == "none" or len(X) < 300:
        return GBDT_GRID[1]
    folds = grouped_folds(groups, 3)
    if not folds:
        return GBDT_GRID[1]
    best, best_score = GBDT_GRID[1], -np.inf
    for params in GBDT_GRID:
        scores = []
        for tr, va in folds:
            if task == "binary" and len(np.unique(y[tr])) < 2:
                continue
            m = make_gbdt(task, backend, seed, params, quantile=quantile, balanced=balanced, monotone=monotone)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X.iloc[tr], y[tr])
            if task == "binary":
                if len(np.unique(y[va])) < 2:
                    continue
                scores.append(average_precision_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
            else:
                scores.append(-np.mean(np.abs(m.predict(X.iloc[va]) - y[va])))
        if scores and np.mean(scores) > best_score:
            best, best_score = params, float(np.mean(scores))
    return best


class Calibrator:
    """Platt (sigmoid) or isotonic recalibration fitted on held-out calibration predictions."""

    def __init__(self, method: str):
        self.method = method

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        if self.method == "isotonic":
            self.model = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(p, y)
        else:
            self.model = LogisticRegression(C=1e6).fit(np.log(p / (1 - p))[:, None], y)
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        if self.method == "isotonic":
            return self.model.predict(p)
        return self.model.predict_proba(np.log(p / (1 - p))[:, None])[:, 1]


def fit_calibrator_checked(p_raw: np.ndarray, y: np.ndarray, method: str) -> tuple[Calibrator | None, str]:
    """Fit a calibrator only where suitable. Isotonic must keep at least 10 distinct levels (otherwise it has flattened
    the ranking) and falls back to Platt. Platt needs a positive slope; with no positive relation between scores and
    outcomes on the calibration term, the model is left uncalibrated and flagged (it does not generalise there)."""
    if len(np.unique(y)) < 2:
        return None, "not calibrated: the calibration term has only one outcome class"
    if method == "isotonic":
        c = Calibrator("isotonic").fit(p_raw, y)
        levels = len(np.unique(np.round(c.transform(p_raw), 6)))
        if levels >= 10:
            return c, f"isotonic ({levels} levels)"
        method_note = f"isotonic collapsed to {levels} level(s); fell back to Platt"
    else:
        method_note = "Platt"
    c = Calibrator("sigmoid").fit(p_raw, y)
    slope = float(c.model.coef_[0][0])
    if slope <= 0:
        return None, f"not calibrated: no positive relation between scores and outcomes on the calibration term (Platt slope {slope:.2f})"
    return c, f"{method_note} (slope {slope:.2f})"


def choose_calibration(method: str, y_calib: np.ndarray) -> str:
    if method != "auto":
        return method
    events = int(np.sum(y_calib))
    return "isotonic" if events >= 200 and len(y_calib) - events >= 200 else "sigmoid"


# ----------------------------------------------------------------------------- regression
class RegressionHead:
    def __init__(self, name: str, numeric: list[str], categorical: list[str], bounds: tuple[float, float],
                 coverage: float, backend: str, seed: int, rule: str, points_scale: list[tuple[float, float]] | None = None,
                 monotone: bool = False):
        self.name, self.bounds, self.coverage = name, bounds, coverage
        self.backend, self.seed, self.rule, self.monotone = backend, seed, rule, monotone
        self.points_scale = points_scale  # [(min_pct, points)] best first, for the GPA rule
        self.prep = TabularPrep(numeric, categorical)
        self.alpha = 1 - coverage
        self.info: dict = {}

    def _pct_to_points(self, pct: np.ndarray) -> np.ndarray:
        out = np.full(len(pct), np.nan)
        for mn, pts in reversed(self.points_scale or []):
            out = np.where(pct >= mn - 1e-9, pts, out)
        return np.where(np.isnan(pct), np.nan, out)

    def _rule(self, df: pd.DataFrame) -> np.ndarray:
        n = len(df)
        get = lambda c: pd.to_numeric(df[c], errors="coerce").values if c in df.columns else np.full(n, np.nan)  # noqa: E731
        cw, frac = get("cw_score_on_due"), get("cw_frac_assessed")
        if self.rule == "gpa":
            prior = get("prior_cgpa")
            cw_pts = self._pct_to_points(cw)
            f = np.clip(np.nan_to_num(frac), 0, 1)
            blend = np.where(np.isnan(prior), cw_pts, f * cw_pts + (1 - f) * prior)
            pred = np.where(np.isnan(cw_pts) | (f <= 0), prior, blend)
        else:
            course = df["course_id"].astype(str).map(self.course_mean).values if "course_id" in df.columns else np.full(n, np.nan)
            pred = np.where(np.isnan(cw) | (np.nan_to_num(frac) <= 0), course.astype(float), cw)
        return np.where(np.isnan(pred), self.train_mean, pred)

    def fit(self, tr: pd.DataFrame, y: np.ndarray, groups: pd.Series, cal: pd.DataFrame, y_cal: np.ndarray, tuning: str) -> RegressionHead:
        self.prep.fit(tr)
        self.train_mean = float(np.mean(y))
        self.course_mean = pd.Series(y, index=tr.index).groupby(tr["course_id"].astype(str)).mean().to_dict() if "course_id" in tr.columns else {}
        Xl = self.prep.linear(tr)
        folds = grouped_folds(groups, 3) or 3
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.b1 = ElasticNetCV(l1_ratio=[0.2, 0.5, 0.9], n_alphas=30, cv=folds, max_iter=5000).fit(Xl, y)
        Xt = self.prep.tree(tr)
        params = _tune_gbdt("quantile", Xt, y, groups, self.backend, self.seed, tuning, quantile=0.5)
        self.info["gbdt_params"] = params
        if self.monotone:  # LightGBM does not support monotone constraints with the quantile objective
            self.info["monotone_constraints"] = "not applied: the quantile objective does not support them"
        lo_q, hi_q = self.alpha / 2, 1 - self.alpha / 2
        self.c1 = {q: make_gbdt("quantile", self.backend, self.seed, params, quantile=q).fit(Xt, y) for q in (lo_q, 0.5, hi_q)}
        self.qkeys = (lo_q, 0.5, hi_q)
        # conformal calibration on the separate calibration term
        self.q_abs = {}
        for m in ("B0", "B1"):
            pt = self._point(cal, m)
            self.q_abs[m] = _conformal_q(np.abs(y_cal - pt), self.alpha)
        lo, _, hi = self._c1_raw(cal)
        self.q_cqr = _conformal_q(np.maximum(lo - y_cal, y_cal - hi), self.alpha)
        self.info.update({"n_train": int(len(y)), "n_calibration": int(len(y_cal)), "b1_alpha": float(self.b1.alpha_),
                          "b1_l1_ratio": float(self.b1.l1_ratio_), "conformal_q": {**self.q_abs, "C1_cqr": self.q_cqr}})
        return self

    def _point(self, df: pd.DataFrame, model: str) -> np.ndarray:
        if model == "B0":
            return self._rule(df)
        if model == "B1":
            return self.b1.predict(self.prep.linear(df))
        return self._c1_raw(df)[1]

    def _c1_raw(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Xt = self.prep.tree(df)
        lo, med, hi = (self.c1[q].predict(Xt) for q in self.qkeys)
        lo, hi = np.minimum(lo, med), np.maximum(hi, med)
        return lo, med, hi

    def predict(self, df: pd.DataFrame, model: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        a, b = self.bounds
        if model == "C1":
            lo, med, hi = self._c1_raw(df)
            lo, hi = lo - self.q_cqr, hi + self.q_cqr
            pt = med
        else:
            pt = self._point(df, model)
            lo, hi = pt - self.q_abs[model], pt + self.q_abs[model]
        return np.clip(pt, a, b), np.clip(lo, a, b), np.clip(hi, a, b)


# ----------------------------------------------------------------------------- ordinal
class ProportionalOdds:
    """Cumulative-logit (proportional odds) model with an L2 penalty on the slopes.
    P(y <= j | x) = sigmoid(theta_j - x.beta); thresholds kept ordered via theta_j = theta_0 + sum exp(eta)."""

    def __init__(self, n_classes: int, l2: float = 1.0):
        self.K, self.l2 = n_classes, l2

    def _unpack(self, w: np.ndarray, p: int) -> tuple[np.ndarray, np.ndarray]:
        beta = w[:p]
        t0, eta = w[p], w[p + 1:]
        theta = t0 + np.concatenate([[0.0], np.cumsum(np.exp(eta))])
        return beta, theta

    def _nll(self, w: np.ndarray, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
        n, p = X.shape
        K = self.K
        beta, theta = self._unpack(w, p)
        eta_x = X @ beta
        th_ext = np.concatenate([[-np.inf], theta, [np.inf]])
        u = th_ext[y + 1] - eta_x
        lo = th_ext[y] - eta_x
        su, sl = expit(u), expit(lo)
        prob = np.clip(su - sl, 1e-12, None)
        nll = -np.sum(np.log(prob)) + 0.5 * self.l2 * beta @ beta
        du = np.where(np.isfinite(u), su * (1 - su), 0.0) / prob
        dl = np.where(np.isfinite(lo), -sl * (1 - sl), 0.0) / prob
        g_eta = -(du + dl)
        g_beta = -(X.T @ g_eta) + self.l2 * beta
        g_theta = np.zeros(K - 1)
        np.add.at(g_theta, y[y < K - 1], du[y < K - 1])
        np.add.at(g_theta, y[y > 0] - 1, dl[y > 0])
        g_theta = -g_theta
        g_t0 = g_theta.sum()
        g_eta_par = np.array([g_theta[i + 1:].sum() * np.exp(w[p + 1 + i]) for i in range(K - 2)])
        return nll, np.concatenate([g_beta, [g_t0], g_eta_par])

    def fit(self, X: np.ndarray, y: np.ndarray) -> ProportionalOdds:
        n, p = X.shape
        cum = np.clip(np.cumsum(np.bincount(y, minlength=self.K))[:-1] / n, 0.02, 0.98)
        th = np.log(cum / (1 - cum))
        th = np.maximum.accumulate(th + np.arange(len(th)) * 1e-3)
        w0 = np.concatenate([np.zeros(p), [th[0]], np.log(np.maximum(np.diff(th), 1e-3))])
        res = minimize(self._nll, w0, args=(X, y), jac=True, method="L-BFGS-B", options={"maxiter": 500})
        self.w, self.p, self.converged = res.x, p, bool(res.success)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        beta, theta = self._unpack(self.w, self.p)
        cdf = expit(theta[None, :] - (X @ beta)[:, None])
        cdf = np.hstack([np.zeros((len(X), 1)), cdf, np.ones((len(X), 1))])
        return np.clip(np.diff(cdf, axis=1), 0, 1)


def _normalize(P: np.ndarray) -> np.ndarray:
    P = np.clip(P, 0, None)
    s = P.sum(1, keepdims=True)
    s[s == 0] = 1
    return P / s


class TemperatureScaler:
    """Temperature scaling for a grade distribution: p_j is replaced by p_j ** (1 / T), renormalised. One parameter,
    fitted by minimising log loss on the calibration term. T > 1 softens overconfident probabilities (and lifts grades
    the model had put at zero); T < 1 sharpens. The order of the grades by probability never changes."""

    BOUNDS = (0.05, 20.0)

    def __init__(self) -> None:
        self.T = 1.0
        self.before = self.after = float("nan")

    @staticmethod
    def apply(P: np.ndarray, T: float) -> np.ndarray:
        L = np.log(np.clip(P, 1e-12, 1.0)) / T
        L -= L.max(axis=1, keepdims=True)
        E = np.exp(L)
        return E / E.sum(axis=1, keepdims=True)

    @staticmethod
    def log_loss(P: np.ndarray, y: np.ndarray) -> float:
        # same clipping as metrics.ordinal_metrics, so the fit minimises exactly the log loss that is reported
        return float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1.0))))

    def fit(self, P: np.ndarray, y: np.ndarray) -> TemperatureScaler:
        from scipy.optimize import minimize_scalar
        y = np.asarray(y, int)
        lo, hi = np.log(self.BOUNDS[0]), np.log(self.BOUNDS[1])
        res = minimize_scalar(lambda t: self.log_loss(self.apply(P, float(np.exp(t))), y), bounds=(lo, hi), method="bounded")
        self.before = self.log_loss(P, y)
        self.after = float(res.fun)
        self.T = float(np.exp(res.x))
        return self


class OrdinalHead:
    def __init__(self, labels: list[str], numeric: list[str], categorical: list[str], backend: str, seed: int,
                 min_class_count: int, letter_scale: bool, monotone: bool = False):
        self.labels, self.K = labels, len(labels)
        self.backend, self.seed, self.min_count, self.letter_scale = backend, seed, min_class_count, letter_scale
        self.monotone = monotone
        self.prep = TabularPrep(numeric, categorical)
        self.info: dict = {}

    def _band_map(self) -> list[int]:
        bands = [lbl[0] for lbl in self.labels]
        order = list(dict.fromkeys(bands))
        return [order.index(b) for b in bands]

    def fit(self, tr: pd.DataFrame, y: np.ndarray, groups: pd.Series, cal: pd.DataFrame, y_cal: np.ndarray, tuning: str) -> OrdinalHead:
        y = y.astype(int)
        self.prep.fit(tr)
        counts = np.bincount(y, minlength=self.K)
        sparse = bool(self.letter_scale and (counts < self.min_count).any())
        self.collapsed = sparse
        if sparse:
            self.bmap = np.array(self._band_map())
            self.Km = int(self.bmap.max() + 1)
            ym = self.bmap[y]
            within = counts + 1.0
            self.within = np.array([within[i] / within[self.bmap == self.bmap[i]].sum() for i in range(self.K)])
        else:
            self.bmap, self.Km, ym = np.arange(self.K), self.K, y
        self.info.update({"class_counts_train": counts.tolist(), "sparse_band_fallback": sparse, "n_train": int(len(y)),
                          "n_calibration": int(len(y_cal))})
        # B0: course-history distribution (training terms only), smoothed toward the global distribution
        glob = (np.bincount(y, minlength=self.K) + 1.0)
        self.glob = glob / glob.sum()
        self.course_dist = {}
        if "course_id" in tr.columns:
            for c, idx in pd.Series(y, index=tr.index).groupby(tr["course_id"].astype(str)):
                cnt = np.bincount(idx.values, minlength=self.K)
                self.course_dist[c] = (cnt + 20 * self.glob) / (cnt.sum() + 20)
        # B1: proportional odds with grouped-CV choice of the L2 strength
        Xl = self.prep.linear(tr)
        best_l2, best = 1.0, np.inf
        folds = grouped_folds(groups, 3) if tuning != "none" else []
        for l2 in ([0.3, 3.0, 30.0] if folds else [3.0]):
            losses = []
            for a, b in folds:
                m = ProportionalOdds(self.Km, l2).fit(Xl[a], ym[a])
                P = m.predict_proba(Xl[b])
                losses.append(-np.mean(np.log(np.clip(P[np.arange(len(b)), ym[b]], 1e-9, 1))))
            score = np.mean(losses) if losses else 0.0
            if score < best:
                best, best_l2 = score, l2
        self.b1 = ProportionalOdds(self.Km, best_l2).fit(Xl, ym)
        self.info.update({"b1_l2": best_l2, "b1_converged": self.b1.converged})
        # C1: cumulative binary GBDTs for P(y >= j)
        Xt = self.prep.tree(tr)
        mono = monotone_vector(list(Xt.columns), outcome_is_risk=False) if self.monotone else None  # P(grade >= j) rises with marks
        # tuned without class weights, exactly like the cumulative models below
        params = _tune_gbdt("binary", Xt, (ym >= max(1, self.Km // 2)).astype(int), groups, self.backend, self.seed, tuning,
                            balanced=False, monotone=mono)
        self.info["gbdt_params"] = params
        self.info["monotone_constraints"] = {c: v for c, v in zip(Xt.columns, mono or [], strict=False) if v}
        self.c1 = []
        for j in range(1, self.Km):
            t = (ym >= j).astype(int)
            if t.min() == t.max():
                self.c1.append(float(t[0]))
            else:
                self.c1.append(make_gbdt("binary", self.backend, self.seed, params, monotone=mono).fit(Xt, t))
        self._calibrate(cal, np.asarray(y_cal, int))
        return self

    def _calibrate(self, cal: pd.DataFrame, y_cal: np.ndarray) -> None:
        """Temperature-scale the B1 and C1 grade probabilities on the calibration term. B0 (the grade mix) is the
        reference and is left as it is. A temperature is kept only if it lowers the calibration log loss."""
        self.temperatures: dict[str, float] = {}
        notes: dict[str, str] = {}
        if len(y_cal) < 10:
            self.info["calibration_checks"] = {m: "not calibrated: fewer than 10 calibration rows" for m in ("B1", "C1")}
            return
        for m in ("B1", "C1"):
            sc = TemperatureScaler().fit(self._raw_proba(cal, m), y_cal)
            if sc.after < sc.before - 1e-9:
                self.temperatures[m] = sc.T
                notes[m] = f"temperature {sc.T:.2f} (calibration log loss {sc.before:.3f} -> {sc.after:.3f})"
            else:
                notes[m] = f"temperature 1 kept (calibration log loss {sc.before:.3f})"
        self.info["calibration_checks"] = notes
        self.info["temperatures"] = dict(self.temperatures)

    def _expand(self, Pm: np.ndarray) -> np.ndarray:
        if not self.collapsed:
            return Pm
        return _normalize(Pm[:, self.bmap] * self.within[None, :])

    def predict_proba(self, df: pd.DataFrame, model: str) -> np.ndarray:
        P = self._raw_proba(df, model)
        T = getattr(self, "temperatures", {}).get(model)  # heads saved before calibration existed have none
        return TemperatureScaler.apply(P, T) if T is not None else P

    def _raw_proba(self, df: pd.DataFrame, model: str) -> np.ndarray:
        n = len(df)
        if model == "B0":
            cid = df["course_id"].astype(str).values if "course_id" in df.columns else np.array([""] * n)
            return _normalize(np.vstack([self.course_dist.get(c, self.glob) for c in cid]))
        if model == "B1":
            return self._expand(_normalize(self.b1.predict_proba(self.prep.linear(df))))
        Xt = self.prep.tree(df)
        q = np.column_stack([np.full(n, m) if isinstance(m, float) else m.predict_proba(Xt)[:, 1] for m in self.c1])
        q = np.minimum.accumulate(q, axis=1)  # monotone: P(y>=j) cannot increase with j
        P = np.column_stack([1 - q[:, 0]] + [q[:, j] - q[:, j + 1] for j in range(q.shape[1] - 1)] + [q[:, -1]])
        return self._expand(_normalize(P))


# ----------------------------------------------------------------------------- risk
class RiskHead:
    DRIVERS = ["cw_score_on_due", "prior_cgpa", "prior_fail_rate", "course_hist_event_rate"]

    def __init__(self, name: str, numeric: list[str], categorical: list[str], backend: str, seed: int, checkpoint: int,
                 monotone: bool = False):
        self.name, self.backend, self.seed, self.checkpoint = name, backend, seed, checkpoint
        self.monotone = monotone
        self.prep = TabularPrep(numeric, categorical)
        self.info: dict = {}
        self.calibrators: dict[str, Calibrator] = {}

    def _b0_fit(self, tr: pd.DataFrame, y: np.ndarray) -> None:
        self.base_rate = float(y.mean())
        self.driver = None
        for d in self.DRIVERS:
            if d == "cw_score_on_due" and self.checkpoint == 0:
                continue
            if d in tr.columns and pd.to_numeric(tr[d], errors="coerce").notna().mean() > 0.3:
                self.driver = d
                break
        if self.driver is None:
            self.edges, self.rates, self.nan_rate = np.array([]), np.array([self.base_rate]), self.base_rate
            return
        v = pd.to_numeric(tr[self.driver], errors="coerce").values
        ok = ~np.isnan(v)
        self.edges = np.unique(np.quantile(v[ok], np.linspace(0, 1, 11)[1:-1]))
        b = np.searchsorted(self.edges, v[ok], side="right")
        m = 10.0
        self.rates = np.array([(y[ok][b == i].sum() + m * self.base_rate) / ((b == i).sum() + m) for i in range(len(self.edges) + 1)])
        self.nan_rate = float((y[~ok].sum() + m * self.base_rate) / ((~ok).sum() + m))

    def _b0(self, df: pd.DataFrame) -> np.ndarray:
        if self.driver is None or self.driver not in df.columns:
            return np.full(len(df), self.base_rate)
        v = pd.to_numeric(df[self.driver], errors="coerce").values
        out = np.full(len(v), self.nan_rate)
        ok = ~np.isnan(v)
        out[ok] = self.rates[np.searchsorted(self.edges, v[ok], side="right")]
        return out

    def fit(self, tr: pd.DataFrame, y: np.ndarray, groups: pd.Series, cal: pd.DataFrame, y_cal: np.ndarray, tuning: str,
            calibration_method: str) -> RiskHead:
        y = y.astype(int)
        self.prep.fit(tr)
        self._b0_fit(tr, y)
        Xl = self.prep.linear(tr)
        folds = grouped_folds(groups, 3) if tuning != "none" else []
        best_c, best = 0.3, -np.inf
        for C in ([0.03, 0.3, 3.0] if folds else [0.3]):
            sc = []
            for a, b in folds:
                if len(np.unique(y[a])) < 2 or len(np.unique(y[b])) < 2:
                    continue
                m = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(Xl[a], y[a])
                sc.append(average_precision_score(y[b], m.predict_proba(Xl[b])[:, 1]))
            s = np.mean(sc) if sc else 0.0
            if s > best:
                best, best_c = s, C
        self.b1 = LogisticRegression(C=best_c, class_weight="balanced", max_iter=2000).fit(Xl, y)
        Xt = self.prep.tree(tr)
        mono = monotone_vector(list(Xt.columns), outcome_is_risk=True) if self.monotone else None
        params = _tune_gbdt("binary", Xt, y, groups, self.backend, self.seed, tuning, balanced=True, monotone=mono)
        self.c1 = make_gbdt("binary", self.backend, self.seed, params, balanced=True, monotone=mono).fit(Xt, y)
        self.info["monotone_constraints"] = {c: v for c, v in zip(Xt.columns, mono or [], strict=False) if v}
        method = choose_calibration(calibration_method, y_cal)
        self.calibration_notes: dict[str, str] = {}
        for m in ("B1", "C1"):
            cal_obj, note = fit_calibrator_checked(self.raw(cal, m), y_cal, method)
            if cal_obj is not None:
                self.calibrators[m] = cal_obj
            self.calibration_notes[m] = note
        if "B1" in self.calibrators and "C1" in self.calibrators:
            self.calibration_notes["E1"] = "average of the calibrated B1 and C1 probabilities"
        # random forest member for E2 (H4, 28 Oct 2026): fitted on the training rows, calibrated on the calibration term
        self.rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1,
                                         random_state=self.seed).fit(self._rf_X(tr), y)
        self.rf.set_params(n_jobs=1)  # parallel prediction sums trees in a varying order; one thread keeps runs bit-for-bit identical
        cal_rf, note_rf = fit_calibrator_checked(self.raw(cal, "RF"), y_cal, method)
        if cal_rf is not None:
            self.calibrators["RF"] = cal_rf
        self.calibration_notes["RF"] = note_rf
        if self.is_calibrated("E2"):
            self.calibration_notes["E2"] = "average of the calibrated B1, C1 and random-forest probabilities"
        self.info["calibration_checks"] = self.calibration_notes
        self.info.update({"n_train": int(len(y)), "n_calibration": int(len(y_cal)), "train_event_rate": float(y.mean()),
                          "b0_driver": self.driver, "b1_C": best_c, "gbdt_params": params, "calibration_method": method,
                          "calibrated_models": sorted(self.calibrators),
                          "imbalance_handling": "class_weight='balanced' on training rows only; probabilities recalibrated on the calibration term"})
        return self

    ENSEMBLES = {"E1": ("B1", "C1"), "E2": ("B1", "C1", "RF")}

    def _rf_X(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.prep.tree(df).apply(pd.to_numeric, errors="coerce").fillna(-1.0)

    def is_calibrated(self, model: str) -> bool:
        if model in self.ENSEMBLES:
            return all(m in self.calibrators for m in self.ENSEMBLES[model])
        return model == "B0" or model in self.calibrators

    def raw(self, df: pd.DataFrame, model: str) -> np.ndarray:
        if model in self.ENSEMBLES:  # built from calibrated members, so the raw score is the probability
            return self.predict_proba(df, model)
        if model == "B0":
            return self._b0(df)
        if model == "B1":
            return self.b1.predict_proba(self.prep.linear(df))[:, 1]
        if model == "RF":
            return self.rf.predict_proba(self._rf_X(df))[:, 1]
        return self.c1.predict_proba(self.prep.tree(df))[:, 1]

    def predict_proba(self, df: pd.DataFrame, model: str) -> np.ndarray:
        if model in self.ENSEMBLES:
            members = self.ENSEMBLES[model]
            return np.mean([self.predict_proba(df, m) for m in members], axis=0)
        p = self.raw(df, model)
        return self.calibrators[model].transform(p) if model in self.calibrators else p

    def explain(self, df: pd.DataFrame, model: str, top: int | None = None) -> list[list[dict]]:
        """Per-row signed contributions to the risk score (before calibration).
        C1 + LightGBM: TreeSHAP (pred_contrib). B1: coefficient x standardised value. Otherwise: replacement with
        the training median (approximate)."""
        out: list[list[dict]] = []
        if model in self.ENSEMBLES:
            # average of the B1 and C1 contributions, matched by input feature (E2's forest share is not broken down)
            parts = [self.explain(df, m) for m in ("B1", "C1")]
            for rows in zip(*parts, strict=True):
                acc: dict[str, float] = {}
                for r in rows:
                    for f in r:
                        acc[f["feature"]] = acc.get(f["feature"], 0.0) + f["contribution"] / 2.0
                method = ("average of the B1 and C1 contributions (" + "; ".join(sorted({r[0]["method"] for r in rows if r})) + ")"
                          + ("; the random forest's share is not broken down" if model == "E2" else ""))
                items = sorted(acc.items(), key=lambda kv: -abs(kv[1]))
                items = items[:top] if top else items
                out.append([{"feature": n, "contribution": float(v), "method": method,
                             "direction": "raises risk" if v > 0 else "lowers risk"} for n, v in items if v != 0])
            return out
        if model == "C1" and self.backend == "lightgbm":
            contrib = self.c1.predict(self.prep.tree(df), pred_contrib=True)[:, :-1]
            names = self.prep.input_columns
            method = "TreeSHAP (log-odds, before calibration)"
        elif model == "B1":
            X = self.prep.linear(df)
            raw = X * self.b1.coef_[0][None, :]
            src = self.prep.linear_source()
            names = list(dict.fromkeys(src))
            contrib = np.column_stack([raw[:, [i for i, s in enumerate(src) if s == nm]].sum(1) for nm in names])
            method = "coefficient x standardised value (log-odds)"
        else:
            base = self.raw(df, model)
            names = self.prep.input_columns
            cols = []
            for nm in names:
                d2 = df.copy()
                d2[nm] = self.prep.medians.get(nm, np.nan) if nm in self.prep.numeric else np.nan
                cols.append(base - self.raw(d2, model))
            contrib = np.column_stack(cols)
            method = "replacement with training median (approximate, probability scale)"
        for i in range(len(df)):
            order = np.argsort(-np.abs(contrib[i]))[:top] if top else np.argsort(-np.abs(contrib[i]))
            out.append([{"feature": names[j], "contribution": float(contrib[i, j]), "method": method,
                         "direction": "raises risk" if contrib[i, j] > 0 else "lowers risk"} for j in order if contrib[i, j] != 0])
        return out
