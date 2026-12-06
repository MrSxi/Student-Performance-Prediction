import numpy as np
import pandas as pd
import pytest
from scipy.optimize import approx_fprime

from studentpred.metrics import (
    binary_metrics,
    bootstrap_ci,
    calibration_intercept_slope,
    decision_curve,
    ordinal_metrics,
    regression_metrics,
)
from studentpred.models.heads import (
    Calibrator,
    OrdinalHead,
    ProportionalOdds,
    RegressionHead,
    RiskHead,
    _conformal_q,
)
from studentpred.service import TIER_ELEVATED, TIER_HIGH, TIER_LOWER, assign_tiers
from studentpred.splits import course_holdout_groups, grouped_folds, term_forward

rng = np.random.default_rng(0)


def test_proportional_odds_gradient_and_probabilities():
    X = rng.normal(size=(60, 3))
    y = np.clip(np.round(X[:, 0] + rng.normal(0, 0.5, 60) + 1.5), 0, 3).astype(int)
    m = ProportionalOdds(4, l2=0.5)
    w = rng.normal(size=3 + 1 + 2) * 0.3
    num = approx_fprime(w, lambda v: m._nll(v, X, y)[0], 1e-6)
    ana = m._nll(w, X, y)[1]
    assert np.allclose(num, ana, atol=1e-3)
    m.fit(X, y)
    P = m.predict_proba(X)
    assert np.allclose(P.sum(1), 1) and (P >= 0).all()
    # monotone: the expected grade rises with the feature that drives it
    grid = np.zeros((5, 3))
    grid[:, 0] = np.linspace(-2, 2, 5)
    exp = m.predict_proba(grid) @ np.arange(4)
    assert np.all(np.diff(exp) > 0)


def _toy(n=600, k=11):
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "course_id": rng.choice(["C1", "C2"], n),
                       "student_id": [f"s{i // 3}" for i in range(n)]})
    y = np.clip(np.round((df.x1 * 2 + rng.normal(0, 1, n)) + k / 2), 0, k - 1).astype(int)
    return df, y


def test_ordinal_head_probabilities_and_sparse_fallback():
    df, y = _toy()
    y[y == 10] = 9  # top grade never observed -> sparse
    labels = ["F", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A"]
    head = OrdinalHead(labels, ["x1", "x2"], ["course_id"], "sklearn_hgb", 0, min_class_count=15, letter_scale=True)
    head.fit(df.iloc[:400], y[:400], df.student_id.iloc[:400], df.iloc[400:], y[400:], "none")
    assert head.info["sparse_band_fallback"]
    for m in ("B0", "B1", "C1"):
        P = head.predict_proba(df.iloc[400:], m)
        assert P.shape == (200, 11)
        assert np.allclose(P.sum(1), 1) and (P >= -1e-12).all()


def test_regression_conformal_coverage():
    n = 1500
    df = pd.DataFrame({"x": rng.uniform(0, 1, n), "course_id": "C", "student_id": [f"s{i}" for i in range(n)],
                       "cw_score_on_due": np.nan, "cw_frac_assessed": 0.0, "prior_cgpa": np.nan})
    y = np.clip(4 * df.x + rng.normal(0, 0.3 + 0.4 * df.x, n), 0, 4).values
    head = RegressionHead("gpa", ["x"], [], (0, 4), 0.8, "sklearn_hgb", 0, "gpa", [(95, 4.0), (0, 0.0)])
    head.fit(df.iloc[:700], y[:700], df.student_id[:700], df.iloc[700:1100], y[700:1100], "none")
    for m in ("B1", "C1"):
        pt, lo, hi = head.predict(df.iloc[1100:], m)
        cov = np.mean((y[1100:] >= lo) & (y[1100:] <= hi))
        assert 0.7 <= cov <= 0.92, (m, cov)
        assert (lo <= pt).all() and (pt <= hi).all()


def test_conformal_quantile_level():
    assert _conformal_q(np.arange(1, 11, dtype=float), 0.2) == 9.0  # ceil(11*0.8)=9 -> 9th smallest


def test_calibrators_monotone_in_unit_interval():
    p = rng.uniform(0, 1, 2000)
    y = (rng.uniform(0, 1, 2000) < p ** 2).astype(int)
    for m in ("sigmoid", "isotonic"):
        c = Calibrator(m).fit(p, y)
        q = c.transform(np.linspace(0, 1, 50))
        assert ((q >= 0) & (q <= 1)).all() and np.all(np.diff(q) >= -1e-12)


def test_metrics_known_values():
    y = np.array([0, 1, 2, 3])
    P = np.eye(4)
    m = ordinal_metrics(y, P)
    assert m["qwk"] == pytest.approx(1.0) and m["within_one"] == 1 and m["brier"] == 0
    P2 = np.roll(np.eye(4), 1, axis=1)  # always one grade higher (wraps for the top)
    assert ordinal_metrics(y, P2)["within_one"] == pytest.approx(0.75)
    r = regression_metrics(np.array([1.0, 2, 3]), np.array([1.0, 2, 4]), np.array([0.5, 1.5, 2.5]), np.array([1.5, 2.5, 2.9]))
    assert r["mae"] == pytest.approx(1 / 3) and r["coverage"] == pytest.approx(2 / 3)


def test_calibration_slope_for_well_calibrated_scores():
    p = rng.uniform(0.02, 0.98, 20000)
    y = (rng.uniform(0, 1, 20000) < p).astype(int)
    a, b = calibration_intercept_slope(y, p)
    assert abs(a) < 0.08 and abs(b - 1) < 0.08
    m = binary_metrics(y, p, capacity=100)
    assert m["capacity"] == 100 and 0 <= m["precision_at_capacity"] <= 1


def test_decision_curve_treat_all():
    y = np.array([1, 0, 0, 1])
    rows = decision_curve(y, np.array([0.9, 0.2, 0.1, 0.6]), np.array([0.5]))
    assert rows[0]["net_benefit_treat_all"] == pytest.approx(0.5 - 0.5 * 1.0)
    assert rows[0]["net_benefit_model"] == pytest.approx(0.5)


def test_bootstrap_ci_resamples_students():
    df = pd.DataFrame({"y": rng.integers(0, 2, 300), "p": rng.uniform(size=300), "student_id": [f"s{i // 3}" for i in range(300)]})
    ci = bootstrap_ci(df, lambda d: {"m": d.p.mean()}, ["m"], resamples=60)
    assert ci["m"][0] < df.p.mean() < ci["m"][1]


def test_tiers_respect_capacity_and_threshold(settings):
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.2, 0.1, 0.05, 0.6, 0.26, 0.24])
    tiers, cap = assign_tiers(p, settings)  # 10% of 10 = 1, threshold 0.25
    assert cap == 1
    assert list(tiers).count(TIER_HIGH) == 1 and tiers[0] == TIER_HIGH
    assert all(t == TIER_ELEVATED for t, v in zip(tiers, p, strict=True) if v >= 0.25 and t != TIER_HIGH)
    assert all(t == TIER_LOWER for t, v in zip(tiers, p, strict=True) if v < 0.25)
    low = np.array([0.1, 0.05])
    t2, _ = assign_tiers(low, settings)
    assert TIER_HIGH not in t2  # capacity alone never promotes a low-probability student


def test_rare_outcomes_get_a_relative_elevated_cutoff(settings):
    """SED fails 1.1% of students, so no chance ever reached 25% and nobody was flagged (debug finding K1)."""
    r = settings.risk
    assert r.elevated_cutoff(None) == 0.25 and r.elevated_cutoff(0.40) == 0.25 and r.elevated_cutoff(0.15) == 0.25  # common: unchanged
    assert abs(r.elevated_cutoff(0.011) - 0.022) < 1e-12  # rare: twice the usual rate
    assert r.model_copy(update={"elevated_relative_multiplier": 0}).elevated_cutoff(0.011) == 0.25  # switched off
    p = np.array([0.20, 0.12, 0.05, 0.03, 0.01, 0.005, 0.004, 0.003, 0.002, 0.001])
    t_fixed, _ = assign_tiers(p, settings)
    t_rel, _ = assign_tiers(p, settings, usual_rate=0.011)
    assert TIER_HIGH not in t_fixed and TIER_ELEVATED not in t_fixed  # the fixed rule flags nobody
    assert t_rel[0] == TIER_HIGH and list(t_rel[1:4]) == [TIER_ELEVATED] * 3 and set(t_rel[4:]) == {TIER_LOWER}
    common = np.array([0.9, 0.6, 0.3, 0.2])
    assert list(assign_tiers(common, settings, usual_rate=0.4)[0]) == list(assign_tiers(common, settings)[0])


def test_splits_are_forward_and_grouped():
    terms = pd.DataFrame({"term_id": ["T1", "T2", "T3", "T4"], "term_order": [0, 1, 2, 3]})
    sp = term_forward(terms)
    assert sp.train == ["T1", "T2"] and sp.calibration == ["T3"] and sp.test == ["T4"]
    with pytest.raises(ValueError):
        term_forward(terms, {"train": ["T3"], "calibration": ["T2"], "test": ["T4"]})
    with pytest.raises(ValueError):
        term_forward(terms, {"train": ["T1", "T2"], "calibration": ["T2"], "test": ["T4"]})
    groups = pd.Series([f"s{i % 25}" for i in range(200)])
    for tr, va in grouped_folds(groups, 3):
        assert not set(groups.iloc[tr]) & set(groups.iloc[va])
    assert len(set(course_holdout_groups(["a", "b", "c", "d"]).values())) == 2


def test_no_random_row_split_helpers():
    import studentpred.splits as S
    assert not hasattr(S, "train_test_split") and not hasattr(S, "KFold")


def test_calibration_safeguards():
    from studentpred.models.heads import fit_calibrator_checked
    p = rng.uniform(0, 1, 3000)
    y = (rng.uniform(0, 1, 3000) < p).astype(int)
    c, note = fit_calibrator_checked(p, y, "isotonic")
    assert c is not None and note.startswith("isotonic")
    # scores with no relation to outcomes: isotonic collapses, Platt slope is not positive -> left uncalibrated
    p_flat = np.full(3000, 0.4) + rng.normal(0, 1e-4, 3000)
    c2, note2 = fit_calibrator_checked(p_flat, (p_flat < 0.4).astype(int), "isotonic")
    assert c2 is None and "not calibrated" in note2
    c3, note3 = fit_calibrator_checked(p, np.zeros(3000, int), "sigmoid")
    assert c3 is None and "one outcome class" in note3


def test_linear_prep_survives_column_constant_in_training():
    # KU Leuven case: course history is a smoothed constant in the first data year (std ~1e-17 from float noise)
    # and varies in later terms. Linear inputs must stay bounded instead of exploding.
    from studentpred.models.prep import Z_CLIP, TabularPrep
    tr = pd.DataFrame({"hist": np.full(200, 0.422) + rng.normal(0, 1e-17, 200), "x": rng.normal(0, 1, 200)})
    prep = TabularPrep(["hist", "x"], []).fit(tr)
    later = pd.DataFrame({"hist": [0.30, 0.55], "x": [0.0, 1e6]})
    z = prep.linear(later)
    assert np.all(np.isfinite(z)) and np.abs(z).max() <= Z_CLIP
    assert np.allclose(z[:, 0], [0.30 - prep.means["hist"], 0.55 - prep.means["hist"]])


def test_subgroup_report_suppression_and_high_tier():
    from studentpred.fairness import abroca, subgroup_report
    n = 2000
    p = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < p).astype(int)
    df = pd.DataFrame({"p": p, "y": y, "g": np.where(np.arange(n) < 1970, "big", "tiny"), "high": p > 0.9})
    rep = subgroup_report(df, "y", "p", ["g", "not_present"], 0.25, min_size=50, min_events=10, high_col="high")
    a = rep["attributes"]["g"]
    assert [x["group"] for x in a["groups"]] == ["big"] and a["suppressed"][0]["group"] == "tiny"
    assert "not_present" not in rep["attributes"] and rep["high_tier_reported"]
    big = a["groups"][0]
    d = df[df.g == "big"]
    assert big["high_tier_rate"] == pytest.approx(d.high.mean())
    assert big["recall_high_tier"] == pytest.approx(d.high[d.y == 1].mean())
    assert big["recall_at_threshold"] == pytest.approx((d.p >= 0.25)[d.y == 1].mean())
    assert abroca(y, p, y, p) == pytest.approx(0.0)


def test_calibration_fit_matches_unpenalised_logistic_regression():
    from sklearn.linear_model import LogisticRegression
    p = rng.uniform(0.05, 0.95, 3000)
    y = (rng.uniform(0, 1, 3000) < np.clip(p * 1.2 - 0.05, 0, 1)).astype(int)
    lp = np.log(p / (1 - p))
    ref = LogisticRegression(penalty=None, tol=1e-10, max_iter=10_000).fit(lp[:, None], y)
    a, b = calibration_intercept_slope(y, p)
    assert b == pytest.approx(ref.coef_[0][0], abs=1e-4)
    assert np.isfinite(a)
    assert np.isnan(calibration_intercept_slope(np.ones(10), np.full(10, 0.5))[1])  # one class: undefined


def test_capacity_applied_per_cohort():
    from studentpred.metrics import capacity_flags
    p = np.array([0.9, 0.8, 0.7, 0.1, 0.2, 0.3])
    cohort = np.array(["T1", "T1", "T1", "T2", "T2", "T2"])
    flags = capacity_flags(p, lambda n: 1, cohort)
    assert flags.tolist() == [True, False, False, False, False, True]  # top 1 in each term, not the top 2 overall
    m = binary_metrics(np.array([1, 0, 0, 0, 0, 1]), p, capacity_for=lambda n: 1, cohorts=cohort, threshold=0.25)
    assert m["capacity"] == 2 and m["precision_at_capacity"] == 1.0 and "net_benefit_at_threshold" in m


def test_selection_requires_skill():
    from studentpred.training import _eligible, _select

    class H:
        calibrators = {"B1": object()}
        is_calibrated = RiskHead.is_calibrated
        ENSEMBLES = RiskHead.ENSEMBLES

    good = {"roc_auc": 0.7, "pr_auc": 0.5, "base_rate": 0.3}
    anti = {"roc_auc": 0.45, "pr_auc": 0.40, "base_rate": 0.45}
    assert _eligible("risk", "B1", good, H()) and not _eligible("risk", "C1", good, H())  # C1 has no accepted calibrator
    assert not _eligible("risk", "B0", anti)
    sel, reason, no_skill = _select("risk", {"B0": anti, "B1": anti, "C1": anti}, set())
    assert sel == "B0" and no_skill and "no demonstrated skill" in reason
    sel, _, no_skill = _select("risk", {"B0": anti, "B1": good, "C1": {"pr_auc": 0.505}}, {"B1", "C1"})
    assert sel == "B1" and not no_skill  # C1 within the margin of B1; B0 does not qualify
    assert _eligible("regression", "C1", {"mae": 0.4}, null_mae=0.5) and not _eligible("regression", "C1", {"mae": 0.6}, null_mae=0.5)
    assert not _eligible("ordinal", "B1", {"qwk": -0.01})


def test_e1_average_is_selected_only_when_it_beats_every_simpler_model():
    from studentpred.training import _eligible, _select

    class H:
        calibrators = {"B1": object(), "C1": object()}
        is_calibrated = RiskHead.is_calibrated
        ENSEMBLES = RiskHead.ENSEMBLES

    assert _eligible("risk", "E1", {"roc_auc": 0.8, "pr_auc": 0.6, "base_rate": 0.4}, H())
    H.calibrators = {"B1": object()}
    assert not _eligible("risk", "E1", {"roc_auc": 0.8, "pr_auc": 0.6, "base_rate": 0.4}, H())  # needs both members calibrated
    met = lambda pr: {"roc_auc": 0.8, "pr_auc": pr, "base_rate": 0.4}  # noqa: E731
    all4 = {"B0", "B1", "C1", "E1"}
    sel, reason, _ = _select("risk", {"B0": met(0.50), "B1": met(0.81), "C1": met(0.80), "E1": met(0.825)}, all4)
    assert sel == "E1" and "average" in reason  # beats B1 (the stronger member) by more than the margin
    sel, reason, _ = _select("risk", {"B0": met(0.50), "B1": met(0.75), "C1": met(0.77), "E1": met(0.775)}, all4)
    assert sel == "C1" and reason.startswith("E1")  # within the margin of C1: the simpler C1 is kept, and the reason says why
    sel, _, _ = _select("ordinal", {"B0": {"qwk": 0.0}, "B1": {"qwk": 0.3}, "C1": {"qwk": 0.35}}, {"B0", "B1", "C1"})
    assert sel == "C1"  # grade heads have no E1 and are unchanged


def test_risk_head_e1_is_the_mean_of_calibrated_members():
    n = 900
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "course_id": rng.choice(["C1", "C2"], n),
                       "student_id": [f"s{i // 3}" for i in range(n)]})
    y = (df.x1 + rng.normal(0, 1, n) > 0.3).astype(int).values
    head = RiskHead("r", ["x1", "x2"], ["course_id"], "sklearn_hgb", 0, 8)
    head.fit(df.iloc[:600], y[:600], df.student_id.iloc[:600], df.iloc[600:], y[600:], "none", "sigmoid")
    te = df.iloc[600:700]
    assert head.is_calibrated("E1") and head.calibration_notes["E1"].startswith("average")
    assert np.allclose(head.predict_proba(te, "E1"), (head.predict_proba(te, "B1") + head.predict_proba(te, "C1")) / 2)
    ex = head.explain(te.iloc[:3], "E1", top=3)
    assert len(ex) == 3 and all(len(r) <= 3 for r in ex) and ex[0][0]["method"].startswith("average of the B1 and C1")


def test_monotone_constraint_on_risk_head():
    from studentpred.models.heads import RiskHead
    n = 1500
    df = pd.DataFrame({"cw_score_on_due": rng.uniform(0, 100, n), "x": rng.normal(size=n), "course_id": "C",
                       "student_id": [f"s{i}" for i in range(n)]})
    y = (rng.uniform(0, 1, n) < 1 / (1 + np.exp((df.cw_score_on_due.values - 60) / 8))).astype(int)
    head = RiskHead("t", ["cw_score_on_due", "x"], ["course_id"], "lightgbm", 0, 8, monotone=True).fit(
        df.iloc[:1000], y[:1000], df.student_id[:1000], df.iloc[1000:], y[1000:], "none", "sigmoid")
    grid = pd.DataFrame({"cw_score_on_due": np.linspace(0, 100, 41), "x": 0.0, "course_id": "C"})
    p = head.raw(grid, "C1")
    assert np.all(np.diff(p) <= 1e-12)  # risk never rises as the coursework score rises
    assert head.info["monotone_constraints"] == {"cw_score_on_due": -1}


def test_temperature_scaling_softens_overconfident_grades():
    from studentpred.models.heads import TemperatureScaler
    k, n = 6, 4000
    y = rng.integers(0, k, n)
    logits = rng.normal(0, 1, (n, k))
    logits[np.arange(n), y] += 1.0  # some real signal
    P = np.exp(4 * logits)  # ... but far too sharp
    P /= P.sum(1, keepdims=True)
    P[np.arange(n) % 7 == 0, :] = np.eye(k)[(y[np.arange(n) % 7 == 0] + 1) % k]  # confident and wrong, zeros elsewhere
    sc = TemperatureScaler().fit(P, y)
    assert sc.T > 1 and sc.after < sc.before  # overconfidence is softened, log loss drops
    Q = TemperatureScaler.apply(P, sc.T)
    assert np.allclose(Q.sum(1), 1) and (Q > 0).all()  # zero probabilities are lifted
    assert (Q.argmax(1) == P.argmax(1)).all()  # the most likely grade never changes


def test_grade_models_must_beat_the_grade_mix_on_log_loss():
    from studentpred.training import _eligible, _ordinal_eligibility_notes
    assert _eligible("ordinal", "C1", {"qwk": 0.2, "log_loss": 1.9}, ref_log_loss=2.0)
    assert not _eligible("ordinal", "C1", {"qwk": 0.2, "log_loss": 2.1}, ref_log_loss=2.0)  # skilful ranking, worse probabilities
    assert not _eligible("ordinal", "B1", {"qwk": -0.1, "log_loss": 1.5}, ref_log_loss=2.0)
    assert _eligible("ordinal", "B0", {"qwk": 0.1, "log_loss": 2.0}, ref_log_loss=2.0)  # the grade mix is the reference itself
    notes = _ordinal_eligibility_notes({"B0": {"qwk": 0.0, "log_loss": 2.0}, "B1": {"qwk": 0.1, "log_loss": 1.9},
                                        "C1": {"qwk": 0.2, "log_loss": 2.1}}, 2.0)
    assert notes["B1"].startswith("qualifies") and "not below the grade mix" in notes["C1"] and "not above 0" in notes["B0"]


def test_ordinal_head_records_temperatures():
    df, y = _toy(n=900)
    head = OrdinalHead([str(i) for i in range(11)], ["x1", "x2"], ["course_id"], "sklearn_hgb", 0, min_class_count=1, letter_scale=False)
    head.fit(df.iloc[:600], y[:600], df.student_id.iloc[:600], df.iloc[600:], y[600:], "none")
    assert set(head.info["calibration_checks"]) == {"B1", "C1"}
    for m in head.temperatures:
        raw, cal = head._raw_proba(df.iloc[600:], m), head.predict_proba(df.iloc[600:], m)
        assert np.allclose(cal.sum(1), 1) and (cal.argmax(1) == raw.argmax(1)).all()
        assert ordinal_metrics(y[600:], cal)["log_loss"] <= ordinal_metrics(y[600:], raw)["log_loss"] + 1e-9


def test_e1_must_beat_the_model_that_would_otherwise_be_used():
    from studentpred.training import _select
    met = lambda pr: {"roc_auc": 0.8, "pr_auc": pr, "base_rate": 0.4}  # noqa: E731
    # C1 does not beat B1 by the margin, so B1 is the incumbent; E1 beats B1 by more than the margin (not C1)
    sel, reason, _ = _select("risk", {"B0": met(0.70), "B1": met(0.842), "C1": met(0.850), "E1": met(0.860)}, {"B0", "B1", "C1", "E1"})
    assert sel == "E1" and "would otherwise be used" in reason and "B1" in reason


def test_feature_set_kept_only_when_it_beats_the_standard_set_by_the_margin():
    from studentpred.features import RICH_FEATURES
    from studentpred.training import _choose_features

    def fake(score_std, score_rich):
        def fit(num):
            rich = any(f in RICH_FEATURES for f in num)
            s = score_rich if rich else score_std
            return {"models": {"B1": {"calibration": {"pr_auc": s}}}, "no_skill": False}, "B1", ("rich" if rich else "std")
        return fit

    num = ["cw_score_on_due", "lms_total", RICH_FEATURES[0], RICH_FEATURES[1]]
    ev, _, head = _choose_features("risk", num, 8, fake(0.70, 0.705))
    assert head == "std" and ev["feature_set"] == "standard" and "did not beat" in ev["feature_choice"]
    ev, _, head = _choose_features("risk", num, 8, fake(0.70, 0.72))
    assert head == "rich" and ev["feature_set"] == "standard + weekly patterns"
    ev, _, head = _choose_features("risk", num, 0, fake(0.70, 0.99))
    assert head == "std" and "feature_choice" not in ev  # week 0: weekly patterns do not exist yet


def test_grade_summary_rules():
    from studentpred.metrics import ordinal_metrics, summarise_grades
    P = np.array([[0.40, 0.00, 0.00, 0.60 - 1e-9, 1e-9],    # most likely 3; median 3; expected 1.8 -> 2
                  [0.30, 0.25, 0.20, 0.15, 0.10],            # most likely 0; median 1; expected 1.5 -> 2
                  [0.0, 0.0, 1.0, 0.0, 0.0]])
    assert summarise_grades(P, "argmax").tolist() == [3, 0, 2]
    assert summarise_grades(P, "median").tolist() == [3, 1, 2]
    assert summarise_grades(P, "expected").tolist() == [2, 2, 2]
    with pytest.raises(ValueError):
        summarise_grades(P, "mode")
    y = np.array([2, 1, 2])
    assert ordinal_metrics(y, P, "median")["accuracy"] == pytest.approx(2 / 3)
    assert ordinal_metrics(y, P)["accuracy"] == pytest.approx(1 / 3)  # argmax stays the default


def test_grade_rule_chosen_on_calibration_only_when_it_beats_argmax_by_the_margin():
    from studentpred.training import choose_grade_rule
    rule, mean = choose_grade_rule([{"argmax": 0.10, "median": 0.20, "expected": 0.25}, {"argmax": 0.12, "median": 0.22, "expected": 0.24}])
    assert rule == "expected" and mean["expected"] == pytest.approx(0.245)
    assert choose_grade_rule([{"argmax": 0.40, "median": 0.405, "expected": 0.39}])[0] == "argmax"  # gain below the margin
    assert choose_grade_rule([])[0] == "argmax"


def test_e2_replaces_the_current_choice_only_when_it_beats_it_by_the_margin():
    from studentpred.training import _select
    met = lambda pr: {"roc_auc": 0.8, "pr_auc": pr, "base_rate": 0.4}  # noqa: E731
    allm = {"B0", "B1", "C1", "E1", "E2"}
    sel, reason, _ = _select("risk", {"B0": met(0.5), "B1": met(0.75), "C1": met(0.77), "E1": met(0.775), "E2": met(0.785)}, allm)
    assert sel == "E2" and reason.startswith("E2") and "C1" in reason  # E1 did not beat C1; E2 beat C1 by the margin
    sel, reason, _ = _select("risk", {"B0": met(0.5), "B1": met(0.75), "C1": met(0.77), "E1": met(0.785), "E2": met(0.79)}, allm)
    assert sel == "E1" and reason.startswith("E2")  # E2 is within the margin of E1, so E1 stays


def test_risk_head_e2_is_the_mean_of_three_calibrated_members():
    n = 900
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "course_id": rng.choice(["C1", "C2"], n),
                       "student_id": [f"s{i // 3}" for i in range(n)]})
    y = (df.x1 + rng.normal(0, 1, n) > 0.3).astype(int).values
    head = RiskHead("r", ["x1", "x2"], ["course_id"], "sklearn_hgb", 0, 8)
    head.fit(df.iloc[:600], y[:600], df.student_id.iloc[:600], df.iloc[600:], y[600:], "none", "sigmoid")
    te = df.iloc[600:700]
    assert head.is_calibrated("E2") and head.calibration_notes["E2"].startswith("average")
    expect = (head.predict_proba(te, "B1") + head.predict_proba(te, "C1") + head.predict_proba(te, "RF")) / 3
    assert np.allclose(head.predict_proba(te, "E2"), expect)
    assert "not broken down" in head.explain(te.iloc[:2], "E2", top=2)[0][0]["method"]


def test_risk_head_with_forest_is_bit_for_bit_reproducible():
    n = 700
    r = np.random.default_rng(5)
    df = pd.DataFrame({"x1": r.normal(size=n), "x2": r.normal(size=n), "course_id": r.choice(["C1", "C2"], n),
                       "student_id": [f"s{i // 3}" for i in range(n)]})
    y = (df.x1 + r.normal(0, 1, n) > 0.3).astype(int).values
    fits = [RiskHead("r", ["x1", "x2"], ["course_id"], "sklearn_hgb", 0, 8).fit(df.iloc[:500], y[:500], df.student_id.iloc[:500],
                                                                                 df.iloc[500:], y[500:], "none", "sigmoid") for _ in range(2)]
    te = df.iloc[500:]
    a, b = fits[0].predict_proba(te, "E2"), fits[1].predict_proba(te, "E2")
    assert np.array_equal(a, b) and np.array_equal(a, fits[0].predict_proba(te, "E2"))


def test_feature_set_pool_and_choice_rule():
    from studentpred.features import RICH_FEATURES
    from studentpred.training import TOOL_FEATURE_SETS, choose_feature_set, feature_sets
    num = ["cw_score_on_due", RICH_FEATURES[0], "asm_mean_score_all", "lms_total", "asm_mean_cma"]
    names = [n for n, _ in feature_sets(num)]
    assert names == ["standard", "standard + weekly patterns", "standard + assessment detail",
                     "standard + assessment detail + weekly patterns"]
    sets = dict(feature_sets(num))
    assert not any(f.startswith("asm_") or f in RICH_FEATURES for f in sets["standard"])
    assert "asm_mean_cma" in sets["standard + assessment detail"] and RICH_FEATURES[0] not in sets["standard + assessment detail"]
    # every set keeps the snapshot column order (as before Phase 4, so deployed models refit identically)
    assert sets["standard + weekly patterns"] == ["cw_score_on_due", RICH_FEATURES[0], "lms_total"]
    assert sets["standard + assessment detail + weekly patterns"] == num
    # Phase 4 decision: the assessment-detail sets were not adopted, so the tool itself never chooses them
    assert TOOL_FEATURE_SETS == ("standard", "standard + weekly patterns")
    # risk margin +0.01 PR-AUC over the standard set; the best qualifying set wins; otherwise standard
    sc = lambda *v: [(n, s, False) for n, s in zip(names, v, strict=True)]  # noqa: E731
    assert choose_feature_set("risk", sc(0.70, 0.705, 0.712, 0.715)) == "standard + assessment detail + weekly patterns"
    assert choose_feature_set("risk", sc(0.70, 0.705, 0.712, 0.709)) == "standard + assessment detail"
    assert choose_feature_set("risk", sc(0.70, 0.705, 0.709, 0.708)) == "standard"
    assert choose_feature_set("regression", [("standard", 10.0, False), ("x", 9.95, False), ("y", 9.8, False)]) == "y"
    assert choose_feature_set("risk", [("standard", 0.70, False), ("x", 0.80, True)]) == "standard"  # no-skill set never chosen


def test_paired_feature_set_rule():
    from sklearn.metrics import average_precision_score

    from studentpred.training import choose_feature_set_paired, paired_gain_lower
    rng = np.random.default_rng(3)
    n = 1500
    groups = np.repeat(np.arange(n // 3), 3)  # three rows per student
    y = rng.integers(0, 2, n)
    weak = y * 0.3 + rng.normal(0, 1, n)
    strong = y * 1.2 + rng.normal(0, 1, n)
    ap = lambda p: float(average_precision_score(y, p))  # noqa: E731
    # a clearly better set has a positive lower bound and is chosen; a copy of the standard set never is
    assert paired_gain_lower(y, groups, strong, weak) > 0
    assert paired_gain_lower(y, groups, weak, weak) == 0
    near = weak + rng.normal(0, 1e-3, n)
    chosen, lower = choose_feature_set_paired([("standard", weak, ap(weak), False), ("near copy", near, ap(near), False),
                                               ("better", strong, ap(strong), False)], y, groups)
    assert chosen == "better" and lower["near copy"] <= 0 < lower["better"]
    # same seed and groups -> identical bounds (every candidate sees the same resampled students)
    assert paired_gain_lower(y, groups, strong, weak) == lower["better"]
    # a no-skill set is never chosen; with no qualifying set the standard set is kept
    assert choose_feature_set_paired([("standard", weak, ap(weak), False), ("x", strong, ap(strong), True)], y, groups)[0] == "standard"
    assert choose_feature_set_paired([("standard", strong, ap(strong), False), ("x", weak, ap(weak), False)], y, groups)[0] == "standard"
