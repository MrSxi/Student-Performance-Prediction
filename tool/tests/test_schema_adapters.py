"""Schema validation, outcome mapping and adapter behaviour (all on SYNTHETIC fixtures)."""

import numpy as np
import pandas as pd
import pytest

from studentpred.adapters import AuthorizationError, load_dataset, normalized_csv, oulad
from studentpred.schema import OutcomeScale, SchemaError, outcome_flags, validate_bundle


def test_valid_bundle(bundle):
    assert len(bundle.tables["enrollments"]) > 100
    assert bundle.is_synthetic


def test_missing_column(bundle):
    bundle.tables["enrollments"] = bundle.tables["enrollments"].drop(columns=["offering_id"])
    with pytest.raises(SchemaError, match="missing column"):
        validate_bundle(bundle)


def test_duplicate_ids(bundle):
    en = bundle.tables["enrollments"]
    bundle.tables["enrollments"] = pd.concat([en, en.head(3)])
    with pytest.raises(SchemaError, match="duplicate"):
        validate_bundle(bundle)


def test_unexpected_label(bundle):
    en = bundle.tables["enrollments"].copy()
    en.loc[en.index[0], "outcome_label"] = "Z+"
    bundle.tables["enrollments"] = en
    with pytest.raises(SchemaError, match="unexpected label"):
        validate_bundle(bundle)


def test_score_out_of_range_and_empty_table(bundle):
    ar = bundle.tables["assessment_results"].copy()
    ar.loc[ar.index[0], "score"] = 140
    bundle.tables["assessment_results"] = ar
    bundle.tables["terms"] = bundle.tables["terms"].iloc[0:0]
    with pytest.raises(SchemaError) as e:
        validate_bundle(bundle)
    msgs = " ".join(e.value.problems)
    assert "outside 0-100" in msgs and "empty" in msgs


def test_incompatible_grade_scale(bundle):
    with pytest.raises(SchemaError, match="grade scale mismatch"):
        validate_bundle(bundle, ["F", "D", "C", "B", "A"])


def test_error_messages_do_not_echo_ids(bundle):
    en = bundle.tables["enrollments"].copy()
    en.loc[en.index[0], "student_id"] = "SECRET-ID-123"
    bundle.tables["enrollments"] = en
    with pytest.raises(SchemaError) as e:
        validate_bundle(bundle)
    assert "SECRET-ID-123" not in str(e.value)


def test_outcome_flags_and_grade_order():
    scale = OutcomeScale(labels=["Fail", "Able to Push", "Borderline", "Pass", "Excellent"], failing_labels=["Fail", "Able to Push"],
                         kind="proxy", name="t", description="t", absent_fail_labels=["X"])
    en = pd.DataFrame({"outcome_label": ["Excellent", "Fail", "X", "W", "Borderline"], "withdrawal_day": [np.nan, np.nan, np.nan, 20, np.nan]})
    f = outcome_flags(en, scale)
    assert f.grade_index.tolist()[0] == 4 and np.isnan(f.grade_index.tolist()[2])
    assert f.fail.tolist() == [False, True, True, False, False]
    assert f.withdrawn.tolist() == [False, False, False, True, False]
    assert f.graded.tolist() == [True, True, False, False, True]


def test_synthetic_withdrawals_respect_deadline(bundle, settings):
    wd = bundle.tables["enrollments"].withdrawal_day.dropna()
    assert (wd <= 7 * settings.calendar.withdrawal_deadline_week - 1).all()


def test_institutional_requires_authorisation(settings, tmp_path):
    s = settings.model_copy(update={"mode": "institutional", "active_dataset": "institutional"}, deep=True)
    with pytest.raises(AuthorizationError):
        load_dataset("institutional", s, institutional_dir=tmp_path)


def test_normalized_csv_round_trip_and_bad_dates(bundle, settings, tmp_path):
    normalized_csv.export(bundle, tmp_path / "x")
    b2 = validate_bundle(normalized_csv.load(tmp_path / "x", settings), settings.grading_scale.letters_low_to_high)
    assert len(b2.tables["enrollments"]) == len(bundle.tables["enrollments"])
    # dates instead of day offsets, with one malformed date
    d = tmp_path / "y"
    normalized_csv.export(bundle, d)
    off = pd.read_csv(d / "offerings.csv")
    off["start_date"] = "2025-09-01"
    off.to_csv(d / "offerings.csv", index=False)
    en = pd.read_csv(d / "enrollments.csv").drop(columns=["registration_day"])
    en["registration_date"] = "2025-08-20"
    en.loc[0, "registration_date"] = "not-a-date"
    en.to_csv(d / "enrollments.csv", index=False)
    with pytest.raises(SchemaError, match="malformed date"):
        normalized_csv.load(d, settings)


def test_empty_csv_file(bundle, settings, tmp_path):
    normalized_csv.export(bundle, tmp_path / "z")
    (tmp_path / "z" / "activity.csv").write_text("", encoding="utf-8")
    with pytest.raises(SchemaError, match="empty"):
        normalized_csv.load(tmp_path / "z", settings)


def _write_oulad_fixture(d):
    """A tiny SYNTHETIC file set in the OULAD format (2 modules x 2 presentations) with '?' missing markers."""
    pd.DataFrame({"code_module": ["AAA", "AAA", "BBB", "BBB"], "code_presentation": ["2013J", "2014J", "2013J", "2014J"],
                  "module_presentation_length": [268, 269, 262, 262]}).to_csv(d / "courses.csv", index=False)
    pd.DataFrame({"code_module": ["AAA", "AAA", "AAA", "BBB", "BBB", "BBB", "AAA", "BBB"],
                  "code_presentation": ["2013J", "2013J", "2013J", "2013J", "2013J", "2013J", "2014J", "2014J"],
                  "id_assessment": [1, 2, 3, 4, 5, 6, 7, 8], "assessment_type": ["TMA", "TMA", "Exam", "CMA", "TMA", "Exam", "TMA", "TMA"],
                  "date": ["19", "54", "?", "20", "60", "?", "20", "25"], "weight": [50, 50, 100, 0, 100, 100, 100, 100]}).to_csv(d / "assessments.csv", index=False)
    pd.DataFrame({"id_site": [10, 11], "code_module": ["AAA", "BBB"], "code_presentation": ["2013J", "2013J"],
                  "activity_type": ["resource", "forumng"], "week_from": ["?", "?"], "week_to": ["?", "?"]}).to_csv(d / "vle.csv", index=False)
    info = pd.DataFrame({"code_module": ["AAA", "AAA", "BBB", "BBB", "AAA"], "code_presentation": ["2013J", "2013J", "2013J", "2013J", "2014J"],
                         "id_student": [1, 2, 3, 4, 1], "gender": ["M", "F", "F", "M", "M"], "region": "X", "highest_education": "A Level or Equivalent",
                         "imd_band": ["?", "10-20%", "?", "0-10%", "?"], "age_band": "0-35", "num_of_prev_attempts": [0, 0, 0, 1, 1],
                         "studied_credits": 60, "disability": "N", "final_result": ["Pass", "Withdrawn", "Fail", "Distinction", "Pass"]})
    info.to_csv(d / "studentInfo.csv", index=False)
    pd.DataFrame({"code_module": info.code_module, "code_presentation": info.code_presentation, "id_student": info.id_student,
                  "date_registration": [-20, -10, -5, "?", -30], "date_unregistration": ["?", 40, "?", "?", "?"]}).to_csv(d / "studentRegistration.csv", index=False)
    pd.DataFrame({"id_assessment": [1, 2, 1, 4, 5, 3, 7], "id_student": [1, 1, 2, 3, 3, 1, 1], "date_submitted": [18, 55, 19, 22, 61, 266, 21],
                  "is_banked": 0, "score": [80, 70, "?", 40, 30, 90, 60]}).to_csv(d / "studentAssessment.csv", index=False)
    pd.DataFrame({"code_module": ["AAA"] * 4 + ["BBB"] * 2, "code_presentation": ["2013J"] * 6, "id_student": [1, 1, 1, 2, 3, 3],
                  "id_site": [10, 10, 10, 10, 11, 11], "date": [-3, 2, 30, 5, 1, 100], "sum_click": [4, 2, 7, 1, 3, 9]}).to_csv(d / "studentVle.csv", index=False)


def test_oulad_adapter_mapping(tmp_path):
    _write_oulad_fixture(tmp_path)
    b = oulad.build(directory=tmp_path, use_cache=False)
    en = b.tables["enrollments"].set_index("enrollment_id")
    assert "4_BBB_2013J" not in en.index  # no registration date -> dropped, with a note
    assert any("no registration date" in n for n in b.notes)
    assert en.loc["2_AAA_2013J", "outcome_label"] == "W" and en.loc["2_AAA_2013J", "withdrawal_day"] == 40
    assert en.loc["3_BBB_2013J", "outcome_label"] == "Fail"
    assert not b.targets["term_gpa"].supported and b.targets["letter"].kind == "proxy"
    ass = b.tables["assessments"].set_index("assessment_id")
    assert ass.loc["3", "is_final_exam"] and ass.loc["3", "due_day"] == 268  # missing exam date -> end of presentation
    act = b.tables["activity"]
    pre = act[(act.enrollment_id == "1_AAA_2013J") & (act.day == -1) & (act.subtype == "resource")]
    assert pre.value.sum() == 4  # pre-start clicks aggregated into week 0 (stored as day -1)
    assert set(act.day.unique()) <= {-1.0} | {7.0 * w - 1 for w in range(1, 60)}  # weekly windows end on week boundaries
    assert en.loc["1_AAA_2013J", "final_mark"] == pytest.approx(75.0)  # (80*50 + 70*50) / 100, exam excluded


def test_oulad_exam_start_day(tmp_path):
    _write_oulad_fixture(tmp_path)
    b = oulad.build(directory=tmp_path, use_cache=False)
    off = b.tables["offerings"].set_index("offering_id")
    assert off.loc["AAA_2013J", "exam_start_day"] == 268  # undated exam -> end of the presentation
    assert b.score_release_lag_days["TMA"] > 0 and b.score_release_lag_days["CMA"] == 0


def test_cache_stamp(tmp_path):
    from studentpred.adapters import cache_is_current, write_cache_stamp
    assert not cache_is_current(tmp_path, "2")  # no stamp = stale
    write_cache_stamp(tmp_path, "2")
    assert cache_is_current(tmp_path, "2") and not cache_is_current(tmp_path, "3")


def _write_kuleuven_fixture(d):
    """A tiny SYNTHETIC file set in the KU Leuven ALPACAS layout: 3 years x 2 courses, 40 users each. The same USER_ID
    numbers occur in both courses, but their results are unrelated (as in the real data)."""
    import json as _json
    rs = np.random.default_rng(1)
    starts = {"1819": ((2018, 9, 24), (2019, 2, 11)), "1920": ((2019, 9, 23), (2020, 2, 10)), "2021": ((2020, 9, 21), (2021, 2, 8))}
    info = {}
    for y, (a, g) in starts.items():
        yy = int("20" + y[:2])
        info[y] = {"Accountancy": {"course_start": list(a), "course_finish": [yy + 1, 1, 11], "exam_weeks": [f"Week 52 of {yy}", f"Week 1 of {yy + 1}"]},
                   "Global economics": {"course_start": list(g), "course_finish": [yy + 1, 6, 28], "exam_weeks": [f"Week 22 of {yy + 1}"]}}
    (d / "course_info.json").write_text(_json.dumps(info), encoding="utf-8")
    ds = d / "dataset"
    ds.mkdir()
    bins = ["Fail", "Able to Push", "Borderline", "Pass", "Excellent"]
    for y in info:
        rows, logs, content = [], [], []
        for course, name in (("ACC", "Accountancy"), ("GE", "Global economics")):
            start = pd.Timestamp(*info[y][name]["course_start"])
            for uid in range(40):
                grade = bins[rs.integers(0, 5)]
                rows.append({"COURSE_ID": name, "USER_ID": uid, "SCORE_CATEGORY_JANUARY": grade if course == "ACC" else "No grade",
                             "SCORE_CATEGORY_JUNE": grade if course == "GE" else "No grade",
                             "PASSED_FIRST_ATTEMPT": int(grade in ("Borderline", "Pass", "Excellent"))})
                for day in (3, 40, 95, 100):  # days 95 and 100 fall in the Accountancy exam period (from day 91)
                    logs.append({"COURSE_ID": name, "USER_ID": uid, "CONTENT_ID": 1, "SESSION_ID": 1,
                                 "TIMESTAMP": (start + pd.Timedelta(days=day, hours=10)).isoformat()})
            content.append({"COURSE_ID": name, "CONTENT_ID": 1, "CONTENT_TYPE": "Course Material"})
        pd.DataFrame(rows).to_excel(ds / f"{y}_course_participation.xlsx", index=False)
        pd.DataFrame(content).to_excel(ds / f"{y}_course_content.xlsx", index=False)
        exam_post = pd.Timestamp(*info[y]["Accountancy"]["course_start"]) + pd.Timedelta(days=96)  # a forum post during the exams
        pd.DataFrame({"COURSE_ID": ["Accountancy"], "USER_ID": [0], "DTCREATED": [exam_post]}).to_excel(ds / f"{y}_df_contribution.xlsx", index=False)
        pd.DataFrame(logs).to_csv(ds / f"{y}_log_activity.csv", index=False)


def test_kuleuven_adapter_ids_and_exam_period(tmp_path, settings):
    from studentpred.adapters import kuleuven
    from studentpred.features import build_snapshots
    _write_kuleuven_fixture(tmp_path)
    b = validate_bundle(kuleuven.build(directory=tmp_path, use_cache=False))
    en = b.tables["enrollments"]
    acc = set(en[en.offering_id == "ACC_1819"].student_id)
    ge = set(en[en.offering_id == "GE_1819"].student_id)
    assert not acc & ge  # the same USER_ID number in two courses is not treated as the same student
    assert any("treated as separate students" in n for n in b.notes)
    off = b.tables["offerings"].set_index("offering_id")
    assert off.loc["ACC_1819", "exam_start_day"] == 91 and off.loc["GE_1819", "exam_start_day"] == 105
    s = settings.model_copy(update={"mode": "public", "active_dataset": "kuleuven"})
    e16 = build_snapshots(b, s, 16).enrollment
    acc16 = e16[e16.course_id == "ACC"]
    assert (acc16.lms_total == 2).all()  # clicks on days 3 and 40 only; days 95 and 100 are in the exam period
    e0 = build_snapshots(b, s, 0).enrollment
    assert e0.insufficient_history.all() and (e0.prior_n_courses.fillna(0) == 0).all()  # no cross-course prior record
