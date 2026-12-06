"""SED (Universiti Malaya) adapter and course-held-out evaluation, on a tiny SYNTHETIC file set in the SED format."""

import json

import numpy as np
import pandas as pd
import pytest

from studentpred.adapters import sed
from studentpred.features import build_snapshots
from studentpred.schema import validate_bundle
from studentpred.splits import assign, split_for

LETTERS_HIGH_FIRST = ["A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "F"]
FLOORS = [89.5, 79.5, 74.5, 69.5, 64.5, 59.5, 54.5, 49.5, 44.5, 39.5, 34.5, 0.0]


def _letter(mark: float) -> str:
    return next(lab for lab, fl in zip(LETTERS_HIGH_FIRST, FLOORS, strict=True) if mark >= fl)


def write_sed_fixture(d, n_courses=24, n_students=60, seed=4):
    """Grades depend on how active a student is in the course, so the heads have something to learn."""
    rs = np.random.default_rng(seed)
    faculties = ["Faculty of Science", "Faculty of Engineering", "Faculty of Law"]
    rows, logs = [], []
    start_utc = pd.Timestamp(2019, 2, 18) - pd.Timedelta(hours=8)  # 00:00 Malaysia time on day 0, in UTC
    for c in range(n_courses):
        cid = 100 + c
        for u in rs.choice(np.arange(1, 400), n_students, replace=False):
            eng = rs.gamma(2.0, 1.0)
            mark = float(np.clip(30 + 18 * eng + rs.normal(0, 8), 0, 100))
            rows.append({"userid": int(u), "courseid": cid, "formatted agreed mark": round(mark, 1), "actual grade": _letter(mark),
                         "faculty": faculties[c % 3]})
            for day in rs.integers(0, 105, int(3 + 6 * eng)):  # teaching weeks only
                logs.append({"component": "mod_resource", "action": "viewed", "target": "course_module", "userid": int(u), "courseid": cid,
                             "timecreated": str(start_utc + pd.Timedelta(days=int(day), hours=int(rs.integers(1, 12))))})
    g = pd.DataFrame(rows)
    g.loc[0, "actual grade"] = "W1"  # a withdrawal: excluded (no date)
    g.loc[1, "actual grade"] = "P"  # a pass/fail outcome: excluded
    g.to_csv(d / "Student_grade_detailed.csv")
    first = g.iloc[2]
    u, cid = int(first.userid), int(first.courseid)
    special = [
        # 20:00 UTC on 17 Feb is 04:00 on 18 Feb in Malaysia: day 0, not pre-term
        {"component": "core", "action": "viewed", "target": "course", "userid": u, "courseid": cid, "timecreated": "2019-02-17 20:00:00"},
        # a grading event (a teacher's action) is never a feature
        {"component": "core", "action": "graded", "target": "user", "userid": u, "courseid": cid, "timecreated": "2019-03-01 03:00:00"},
        # exam period (from day 112): never a feature
        {"component": "mod_quiz", "action": "submitted", "target": "attempt", "userid": u, "courseid": cid, "timecreated": "2019-06-12 03:00:00"},
    ]
    pd.DataFrame(logs + special).to_csv(d / "Student_log.csv")
    return g, u, cid


def test_sed_mapping_time_zone_and_exclusions(tmp_path, settings):
    g, u, cid = write_sed_fixture(tmp_path)
    b = validate_bundle(sed.build(directory=tmp_path, use_cache=False))
    en = b.tables["enrollments"]
    assert len(en) == len(g) - 2 and set(en.outcome_label) <= set(sed.LETTERS)
    assert any("withdrawals" in n for n in b.notes) and any("non-letter" in n for n in b.notes)
    assert b.outcome_scale.kind == "external" and b.targets["letter"].kind == "external"
    assert not b.targets["term_gpa"].supported and b.targets["score_proxy"].supported
    act = b.tables["activity"]
    eid = f"U{u}_C{cid}"
    mine = act[act.enrollment_id == eid]
    assert not (mine.day == -1).any()  # the 20:00 UTC event became day 0 (Malaysia time), not pre-term
    assert (mine.subtype == "course_view").any() and not (mine.subtype == "grading").any()
    s = settings.model_copy(update={"mode": "public", "active_dataset": "sed"})
    snap16 = build_snapshots(b, s, 16)
    assert snap16.cutoff == 111  # categorical context must not disturb the checkpoint cut-off
    e16 = snap16.enrollment.set_index("enrollment_id")
    e12 = build_snapshots(b, s, 12).enrollment.set_index("enrollment_id")
    assert e16.loc[eid, "lms_quiz_attempt"] == 0  # the exam-period quiz is after the cut-off (day 111)
    assert (build_snapshots(b, s, 0).enrollment.insufficient_history).all()  # no prior record in a single semester
    assert e16.loc[eid, "lms_total"] >= e12.loc[eid, "lms_total"]
    assert set(e16.faculty) <= {"Faculty of Science", "Faculty of Engineering", "Faculty of Law"}


def test_sed_course_split_is_disjoint_and_stratified(tmp_path):
    write_sed_fixture(tmp_path)
    b = sed.build(directory=tmp_path, use_cache=False)
    sp = split_for(b.tables["terms"], b.term_split, b.course_split)
    assert sp.unit == "course"
    parts = [set(sp.train), set(sp.calibration), set(sp.test)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    off = b.tables["offerings"].set_index("course_id")
    assert parts[0] | parts[1] | parts[2] == set(off.index)
    en = b.tables["enrollments"].merge(b.tables["offerings"][["offering_id", "course_id"]], on="offering_id")
    share = assign(en, sp).value_counts(normalize=True)
    assert share["train"] > 0.45 and share["test"] > 0.1 and share["calibration"] > 0.1
    with pytest.raises(ValueError):
        split_for(b.tables["terms"], None, {"train": ["C1"], "calibration": ["C1"], "test": ["C2"]})


def test_sed_course_holdout_training_end_to_end(tmp_path, settings):
    from studentpred.service import PredictionService
    from studentpred.training import train
    d = tmp_path / "raw"
    d.mkdir()
    write_sed_fixture(d)
    b = validate_bundle(sed.build(directory=d, use_cache=False))
    s = settings.model_copy(update={"mode": "public", "active_dataset": "sed",
                                    "model": settings.model.model_copy(update={"tuning": "none", "bootstrap_resamples": 0})})
    art = train("sed", s, bundle=b, out_root=tmp_path / "arts", checkpoints=[8], log=lambda *a: None)
    man = json.loads((art / "manifest.json").read_text())
    ev = json.loads((art / "evaluation.json").read_text())["checkpoints"]["8"]
    assert man["split"]["unit"] == "course" and set(man["split"]["test"]).isdisjoint(man["split"]["train"])
    cats = man["heads"]["letter_w8"]["categorical_features"]
    assert "course_id" not in cats and "faculty" in cats  # unseen test courses: course identity is not a feature
    assert {"letter", "score_proxy"} <= set(ev["heads"])
    assert ev["heads"]["letter"]["models"]["B0"]["test"]["n"] > 0
    assert "course_transfer" not in ev["heads"].get("risk_fw", {})  # the split itself already holds courses out
    snap = build_snapshots(b, s, 8).enrollment
    test_rows = snap[snap.course_id.isin(man["split"]["test"])].head(3)
    r = PredictionService(art, s).predict(test_rows, 8)[0]
    assert r["outputs"]["letter"]["kind"] == "external" and "p_passing" in r["outputs"]["letter"]
    assert r["outputs"]["score_proxy"]["kind"] == "external"
    assert "whole courses held out" in r["validation_scope"]
