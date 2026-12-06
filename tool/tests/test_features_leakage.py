"""Checkpoint cut-off and leakage tests: inject future or target-derived information and verify that
earlier checkpoint features (and predictions) do not change."""

import numpy as np
import pandas as pd
import pytest

from studentpred.features import build_snapshots
from studentpred.timeline import cutoff_day

CKS = [0, 4, 8, 12, 16]


def feats(bundle, settings, k):
    s = build_snapshots(bundle, settings, k)
    return s.enrollment.set_index("enrollment_id")[s.feature_cols].sort_index(), s


def assert_same(a, b):
    pd.testing.assert_frame_equal(a, b, check_dtype=False, check_exact=False, rtol=1e-12)


@pytest.mark.parametrize("k", CKS[:-1])
def test_future_activity_does_not_change_features(bundle, settings, k):
    before, _ = feats(bundle, settings, k)
    act = bundle.tables["activity"]
    c = cutoff_day(k)
    future = act.sample(500, random_state=1).copy()
    future["day"] = c + 1 + (future.day.abs() % 30)
    future["value"] = 10_000.0
    bundle.tables["activity"] = pd.concat([act, future], ignore_index=True)
    after, _ = feats(bundle, settings, k)
    assert_same(before, after)


@pytest.mark.parametrize("k", CKS)
def test_late_submissions_and_early_scores_are_invisible(bundle, settings, k):
    before, _ = feats(bundle, settings, k)
    c = cutoff_day(k)
    ar = bundle.tables["assessment_results"].copy()
    due = bundle.tables["assessments"].set_index("assessment_id").due_day
    # (a) a submission after the cut-off; (b) a submission before the cut-off for an item due after it
    late = ar.sample(300, random_state=2).copy()
    late["submitted_day"] = c + 3
    late["score"] = 0.0
    early = ar[ar.assessment_id.map(due) > c].head(300).copy()
    early["submitted_day"] = min(c, 0)
    early["score"] = 100.0
    mod = ar.set_index(["enrollment_id", "assessment_id"])
    for chg in (late, early):
        mod.loc[chg.set_index(["enrollment_id", "assessment_id"]).index, ["submitted_day", "score"]] = chg[["submitted_day", "score"]].values
    bundle.tables["assessment_results"] = mod.reset_index()
    after, snap = feats(bundle, settings, k)
    # rows whose visible submissions were changed may differ only if the change was visible: (a) was visible before
    changed = set(late[(late.assessment_id.map(due) <= c)].enrollment_id) & set(ar[(ar.submitted_day <= c)].enrollment_id)
    keep = [i for i in before.index if i not in changed]
    # classmate-relative features (percentiles, ratios to the median) legitimately move when a classmate's visible
    # record changes, so they are compared only in offerings where nobody's record changed
    peer = [col for col in before.columns if col.endswith("_pct") or col.endswith("_rel")]
    # assessment-detail features deliberately count work handed in before it is due (it is known at the cut-off), so they
    # react to change (b); their own rules are tested in test_assessment_detail_counts_only_what_is_known_at_the_cutoff
    own = [col for col in before.columns if col not in peer and not col.startswith("asm_")]
    assert_same(before.loc[keep, own], after.loc[keep, own])
    off = snap.enrollment.set_index("enrollment_id").offering_id
    touched = set(off.reindex(list(changed)).dropna())
    quiet = [i for i in keep if off[i] not in touched]
    assert_same(before.loc[quiet, peer], after.loc[quiet, peer])


def test_final_exam_never_used(bundle, settings):
    before, _ = feats(bundle, settings, 16)
    ar = bundle.tables["assessment_results"].copy()
    exams = set(bundle.tables["assessments"].query("is_final_exam").assessment_id)
    ar.loc[ar.assessment_id.isin(exams), "score"] = 0.0
    ar.loc[ar.assessment_id.isin(exams), "submitted_day"] = 0.0  # even if (wrongly) stamped early
    bundle.tables["assessment_results"] = ar
    after, _ = feats(bundle, settings, 16)
    assert_same(before, after)


@pytest.mark.parametrize("k", [0, 8, 16])
def test_current_and_future_outcomes_do_not_change_features(bundle, settings, k):
    before, snap = feats(bundle, settings, k)
    terms = bundle.tables["terms"].sort_values("term_order").term_id.tolist()
    off = bundle.tables["offerings"].set_index("offering_id").term_id
    en = bundle.tables["enrollments"].copy()
    target_term = terms[2]
    mask = en.offering_id.map(off).isin(terms[2:])  # current and later terms
    en.loc[mask & (en.outcome_label != "W"), "outcome_label"] = "F"
    en.loc[mask, "final_mark"] = 1.0
    bundle.tables["enrollments"] = en
    tr = bundle.tables["term_records"].copy()
    tr.loc[tr.term_id.isin(terms[2:]), "term_gpa"] = 0.0
    bundle.tables["term_records"] = tr
    after, _ = feats(bundle, settings, k)
    rows = snap.enrollment[snap.enrollment.term_id.isin([terms[0], target_term])].enrollment_id
    assert_same(before.loc[sorted(rows)], after.loc[sorted(rows)])


def test_week0_has_no_in_term_information(bundle, settings):
    s = build_snapshots(bundle, settings, 0)
    e = s.enrollment
    for col in ("cw_score_on_due", "cw_score_mean", "att_rate", "lms_total", "lms_last2w"):
        assert e[col].isna().all(), col
    assert (e.cw_n_due == 0).all()
    assert (e.registration_day <= -1).all()  # late registrations are not in the week-0 population
    # students with no prior record and no admission score are flagged, not given an individual prediction
    flagged = e[e.insufficient_history]
    assert len(flagged) > 0
    assert flagged.admission_score.isna().all() and (flagged.prior_n_courses.fillna(0) == 0).all()


def test_population_excludes_earlier_withdrawals_only(bundle, settings):
    en = bundle.tables["enrollments"]
    wd = en[en.withdrawal_day.notna()]
    for k in (4, 8):
        c = cutoff_day(k)
        pop = set(build_snapshots(bundle, settings, k).enrollment.enrollment_id)
        assert not (set(wd[wd.withdrawal_day <= c].enrollment_id) & pop)
        later = set(wd[(wd.withdrawal_day > c) & (wd.registration_day <= c)].enrollment_id)
        assert later <= pop


def test_withdrawal_event_impossible_after_deadline(bundle, settings):
    s = build_snapshots(bundle, settings, settings.calendar.withdrawal_deadline_week)
    assert s.enrollment.y_withdrawn.sum() == 0  # the risk event is a final F only from the deadline on


def test_labels_never_in_feature_list(bundle, settings):
    for k in CKS:
        s = build_snapshots(bundle, settings, k)
        assert not [f for f in s.feature_cols if f.startswith("y_")]
        assert "final_mark" not in s.feature_cols and "outcome_label" not in s.feature_cols
        assert not set(s.term_feature_cols) & {"y_term_gpa", "term_gpa"}


def test_term_withdrawn_to_date_uses_cutoff(bundle, settings):
    s4 = build_snapshots(bundle, settings, 4).student_term
    s8 = build_snapshots(bundle, settings, 8).student_term
    assert s4.n_withdrawn_to_date.sum() <= s8.n_withdrawn_to_date.sum()


def test_course_history_uses_earlier_terms_only(bundle, settings):
    s = build_snapshots(bundle, settings, 8).enrollment
    first = bundle.tables["terms"].sort_values("term_order").term_id.iloc[0]
    assert s[s.term_id == first].course_hist_event_rate.isna().all()
    assert s[s.term_id == first].prior_cgpa.isna().all()


def test_prior_lag_for_overlapping_terms(bundle, settings, monkeypatch):
    import studentpred.features as F
    monkeypatch.setitem(F.PRIOR_LAG, "synthetic", 2)
    s = build_snapshots(bundle, settings, 0).enrollment
    second = bundle.tables["terms"].sort_values("term_order").term_id.iloc[1]
    assert s[s.term_id == second].prior_cgpa.isna().all()  # with lag 2, term 1's results are not yet visible


def test_predictions_unchanged_by_future_rows(trained):
    """End to end: predictions for a checkpoint do not move when post-cut-off rows are injected."""
    from studentpred.service import PredictionService
    svc = PredictionService(trained["artifact"], trained["settings"])
    b, s = trained["bundle"], trained["settings"]
    k = 4
    snap = build_snapshots(b, s, k).enrollment
    p1 = [r["outputs"]["risk_fw"].get("probability") for r in svc.predict(snap, k)]
    act = b.tables["activity"]
    fut = act.sample(1000, random_state=3).copy()
    fut["day"] = cutoff_day(k) + 5
    fut["value"] = 9999.0
    b2 = type(b)(**{**b.__dict__, "tables": {**b.tables, "activity": pd.concat([act, fut], ignore_index=True)}})
    snap2 = build_snapshots(b2, s, k).enrollment
    p2 = [r["outputs"]["risk_fw"].get("probability") for r in svc.predict(snap2, k)]
    assert np.allclose(np.array(p1, float), np.array(p2, float), equal_nan=True)


# ----------------------------------------------------------------------------- exam period, score release, late withdrawals
def test_exam_period_records_never_used(bundle, settings):
    """Week 16 = all coursework before the final exam: nothing dated in the exam week may enter, and the week-16
    snapshot equals the one at the end of week 15 (the last teaching week)."""
    before, _ = feats(bundle, settings, 16)
    exam_start = int(bundle.tables["offerings"].exam_start_day.iloc[0])
    act = bundle.tables["activity"]
    exam_rows = act.sample(400, random_state=4).copy()
    exam_rows["day"] = exam_start + (exam_rows.index.to_series() % 7).values  # attendance and LMS during the exam week
    exam_rows["value"] = 5_000.0
    bundle.tables["activity"] = pd.concat([act, exam_rows], ignore_index=True)
    after, _ = feats(bundle, settings, 16)
    assert_same(before, after)
    week15, _ = feats(bundle, settings, 15)
    assert_same(after.drop(columns=["elapsed_frac"]), week15.drop(columns=["elapsed_frac"]))


def test_scores_hidden_until_released(bundle, settings):
    """A submitted item counts as submitted at once, but its score only once released (marking turnaround)."""
    k = 8
    bundle.score_release_lag_days = {"default": 0.0}
    s0 = build_snapshots(bundle, settings, k).enrollment.set_index("enrollment_id")
    bundle.score_release_lag_days = {"default": 30.0}
    s30 = build_snapshots(bundle, settings, k).enrollment.set_index("enrollment_id")
    assert (s0.cw_n_pending == 0).all()
    assert (s30.cw_n_pending > 0).any()
    pd.testing.assert_series_equal(s0.cw_n_missing, s30.cw_n_missing)  # submission status does not depend on marking
    # an explicit released_day overrides the lag
    ar = bundle.tables["assessment_results"].copy()
    ar["released_day"] = ar.submitted_day
    bundle.tables["assessment_results"] = ar
    s_rel = build_snapshots(bundle, settings, k).enrollment.set_index("enrollment_id")
    pd.testing.assert_series_equal(s_rel.cw_score_on_due, s0.cw_score_on_due)


def test_score_released_after_cutoff_is_invisible(bundle, settings):
    k = 8
    c = cutoff_day(k)
    before = build_snapshots(bundle, settings, k).enrollment.set_index("enrollment_id")
    ar = bundle.tables["assessment_results"].copy()
    ar["released_day"] = ar.submitted_day
    bundle.tables["assessment_results"] = ar
    ref = build_snapshots(bundle, settings, k).enrollment.set_index("enrollment_id")
    ar.loc[ar.submitted_day <= c, "released_day"] = c + 1  # every score released one day too late
    ar.loc[ar.submitted_day <= c, "score"] = 0.0
    bundle.tables["assessment_results"] = ar
    late = build_snapshots(bundle, settings, k).enrollment.set_index("enrollment_id")
    assert late.cw_score_mean.isna().all() and (late.cw_n_pending >= 0).all()
    pd.testing.assert_series_equal(late.cw_n_missing, ref.cw_n_missing)
    assert len(before) == len(late)


def test_withdrawal_after_deadline_is_left_unlabelled(bundle, settings):
    en = bundle.tables["enrollments"].copy()
    wd = en.withdrawal_day.notna()
    late_ids = en[wd].enrollment_id.head(5).tolist()
    en.loc[en.enrollment_id.isin(late_ids), "withdrawal_day"] = cutoff_day(settings.calendar.withdrawal_deadline_week) + 10
    bundle.tables["enrollments"] = en
    s = build_snapshots(bundle, settings, 8)
    rows = s.enrollment[s.enrollment.enrollment_id.isin(late_ids)]
    assert len(rows) and rows.y_event_fw.isna().all()
    assert s.late_withdrawals_unlabelled == len(rows)


def test_weekly_pattern_features_follow_their_definitions():
    from studentpred.features import _weekly_patterns
    # cut-off day 27 = 4 complete teaching weeks (0-3). E1: active in weeks 0 and 1 only (last click day 13);
    # E2: active every week with rising clicks; E3: only pre-term clicks (day -1).
    clicks = pd.DataFrame({"enrollment_id": ["E1", "E1", "E2", "E2", "E2", "E2", "E3"],
                           "day": [6.0, 13.0, 6.0, 13.0, 20.0, 27.0, -1.0], "value": [5, 5, 1, 2, 3, 4, 7.0]})
    clicks["_cut"] = 27.0
    out = _weekly_patterns(clicks, clicks._cut.values)
    assert out.loc["E1", "_lms_inactive_weeks_end"] == 2 and out.loc["E1", "_lms_days_since_active"] == 14
    assert np.isnan(out.loc["E1", "_lms_last1w"]) or out.loc["E1", "_lms_last1w"] == 0
    assert out.loc["E2", "_lms_inactive_weeks_end"] == 0 and out.loc["E2", "_lms_days_since_active"] == 0
    assert out.loc["E2", "_lms_last1w"] == 4 and out.loc["E2", "_lms_week_slope"] > 0
    assert out.loc["E3", "_lms_days_since_active"] == 28  # pre-term activity counts for recency only


@pytest.mark.parametrize("k", [4, 8, 12])
def test_assessment_detail_counts_only_what_is_known_at_the_cutoff(bundle, settings, k):
    """Assessment detail: (a) anything submitted after the cut-off never counts; (b) work handed in early (by the cut-off,
    due later) counts as a submission, but its score only once released; (c) a score not yet released never counts."""
    from studentpred.features import ASM_FEATURES, asm_kind_feature, asm_kinds
    c = cutoff_day(k)
    asm = list(ASM_FEATURES) + [asm_kind_feature(x) for x in asm_kinds(bundle)]
    before, _ = feats(bundle, settings, k)
    ar = bundle.tables["assessment_results"]
    ass = bundle.tables["assessments"]
    # (a) brand-new submissions after the cut-off, with extreme scores: nothing moves
    extra = ar.sample(200, random_state=5).copy()
    extra["submitted_day"] = c + 1
    extra["score"] = 0.0
    extra["assessment_id"] = extra.assessment_id + "_late"
    late_items = ass[ass.assessment_id.isin(set(ar.assessment_id))].copy()
    late_items["assessment_id"] = late_items.assessment_id + "_late"
    b2 = bundle
    b2.tables["assessments"] = pd.concat([ass, late_items], ignore_index=True)
    b2.tables["assessment_results"] = pd.concat([ar, extra], ignore_index=True)
    after, _ = feats(b2, settings, k)
    assert_same(before[asm], after[asm])
    b2.tables["assessments"], b2.tables["assessment_results"] = ass, ar
    # (b) and (c): one enrollment hands in an item due after the cut-off, on the cut-off day itself
    lag = max(bundle.score_release_lag_days.values() or [0.0])
    item = ass[(ass.due_day > c) & ~ass.is_final_exam.astype(bool)].iloc[0]
    eid = before.index[0]
    sub = pd.DataFrame({"enrollment_id": [eid], "assessment_id": [item.assessment_id], "submitted_day": [float(c)],
                        "score": [3.0], "is_banked": [0.0]})
    keep = ar[~((ar.enrollment_id == eid) & (ar.assessment_id == item.assessment_id))]
    b2.tables["assessment_results"] = pd.concat([keep, sub], ignore_index=True)
    early, _ = feats(b2, settings, k)
    b2.tables["assessment_results"] = keep
    base, _ = feats(b2, settings, k)
    b2.tables["assessment_results"] = ar
    assert early.loc[eid, "asm_n_not_yet_due"] == base.loc[eid, "asm_n_not_yet_due"] + 1  # the early submission counts
    if lag > 0:  # submitted on the cut-off day, released later: its score of 3 must not be visible yet
        pd.testing.assert_series_equal(early.loc[eid, ["asm_mean_score_all", "asm_first_score"]],
                                       base.loc[eid, ["asm_mean_score_all", "asm_first_score"]], check_names=False)
