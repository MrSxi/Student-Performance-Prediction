"""Open University Learning Analytics Dataset (OULAD) adapter.

Source: Kuzilek, Hlosta & Zdrahal (2017), Scientific Data 4:170171; UCI ML Repository id 349;
licence CC BY 4.0. Download with `python -m studentpred download oulad` (user-approved) or
manually from https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset
and unzip into data/raw/oulad/. Raw files are not redistributed with this project.

Outcome mapping (explicit, documented):
  final_result Withdrawn -> "W" (timing = date_unregistration)
  final_result Fail / Pass / Distinction -> ordinal PROXY scale Fail < Pass < Distinction
OULAD has NO GPA and NO letter grade. The letter head on this dataset is an ordinal *proxy*
(conditional on not withdrawing); the GPA heads are unsupported. A "coursework score proxy"
(weighted TMA/CMA mean, 0-100, unsubmitted = 0) is offered as a clearly labelled regression proxy.
Dates in OULAD are already day offsets from the presentation start (day 0).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..schema import DatasetBundle, FeatureInfo, OutcomeScale, TargetSupport
from . import cache_is_current, write_cache_stamp

CACHE_VERSION = "2"  # 2: versioned cache (21 Oct 2026); exam_start_day and score release lags are derived in _bundle
# Score release lag (days after submission before a score is visible to advisors). OULAD has no release dates.
# CMAs are computer-marked (score immediate). TMAs are tutor-marked; ~10 working days (14 calendar days) is an
# ASSUMPTION about turnaround, not a documented OULAD field. Scores visible on the submission day overstate
# what an advisor would know at a checkpoint.
RELEASE_LAG_DAYS = {"CMA": 0.0, "TMA": 14.0}
REQUIRED_FILES = ["courses.csv", "assessments.csv", "vle.csv", "studentInfo.csv", "studentRegistration.csv",
                  "studentAssessment.csv", "studentVle.csv"]
TOP_SUBTYPES = ["oucontent", "resource", "forumng", "quiz", "homepage", "subpage", "url", "ouwiki"]
EDU_ORDER = {"No Formal quals": 0, "Lower Than A Level": 1, "A Level or Equivalent": 2,
             "HE Qualification": 3, "Post Graduate Qualification": 4}
TERM_ORDER = ["2013B", "2013J", "2014B", "2014J"]


def raw_dir() -> Path:
    return paths.RAW_DIR / "oulad"


def missing_files(directory: Path | None = None) -> list[str]:
    d = directory or raw_dir()
    return [f for f in REQUIRED_FILES if not (d / f).exists()]


def _eid(mod: pd.Series, pres: pd.Series, stu: pd.Series) -> pd.Series:
    return stu.astype(str) + "_" + mod.astype(str) + "_" + pres.astype(str)


def build(directory: Path | None = None, use_cache: bool = True) -> DatasetBundle:
    d = directory or raw_dir()
    use_cache = use_cache and directory is None
    miss = missing_files(d)
    if miss:
        raise FileNotFoundError(
            "OULAD files not found in " + str(d) + ": " + ", ".join(miss)
            + ". Run `python -m studentpred download oulad` or follow README 'Data access'.")
    cache = paths.PROCESSED_DIR / "oulad"
    if use_cache and (cache / "enrollments.parquet").exists() and cache_is_current(cache, CACHE_VERSION):
        tables = {p.stem: pd.read_parquet(p) for p in cache.glob("*.parquet")}
        cached_notes = (cache / "notes.txt").read_text(encoding="utf-8").splitlines() if (cache / "notes.txt").exists() else []
        return _bundle(tables, cached_notes)

    notes: list[str] = []
    courses = pd.read_csv(d / "courses.csv", na_values=["?"])
    info = pd.read_csv(d / "studentInfo.csv", na_values=["?"])
    reg = pd.read_csv(d / "studentRegistration.csv", na_values=["?"])
    ass = pd.read_csv(d / "assessments.csv", na_values=["?"])
    sa = pd.read_csv(d / "studentAssessment.csv", na_values=["?"])
    vle = pd.read_csv(d / "vle.csv", na_values=["?"])

    terms = pd.DataFrame({"term_id": TERM_ORDER, "term_order": range(len(TERM_ORDER)),
                          "label": ["Feb 2013 (2013B)", "Oct 2013 (2013J)", "Feb 2014 (2014B)", "Oct 2014 (2014J)"]})
    offerings = pd.DataFrame({
        "offering_id": courses.code_module + "_" + courses.code_presentation,
        "course_id": courses.code_module, "term_id": courses.code_presentation,
        "credits": np.nan, "length_days": courses.module_presentation_length.astype(float), "start_date": ""})

    en = info.merge(reg, on=["code_module", "code_presentation", "id_student"], how="left")
    en["enrollment_id"] = _eid(en.code_module, en.code_presentation, en.id_student)
    en["offering_id"] = en.code_module + "_" + en.code_presentation
    en["student_id"] = en.id_student.astype(str)
    n0 = len(en)
    en = en[en.date_registration.notna()].copy()
    if n0 - len(en):
        notes.append(f"Dropped {n0 - len(en)} enrollments with no registration date (cannot place them at a checkpoint).")
    wd = en.final_result.eq("Withdrawn")
    unknown_w = wd & en.date_unregistration.isna()
    if unknown_w.any():
        notes.append(f"Dropped {int(unknown_w.sum())} 'Withdrawn' enrollments with no unregistration date (withdrawal timing unknown).")
        en = en[~unknown_w].copy()
        wd = en.final_result.eq("Withdrawn")
    odd = (~wd) & en.date_unregistration.notna()
    if odd.any():
        notes.append(f"Ignored unregistration dates on {int(odd.sum())} enrollments whose final_result is not Withdrawn.")
    en["registration_day"] = en.date_registration.astype(float)
    en["withdrawal_day"] = np.where(wd, en.date_unregistration, np.nan).astype(float)
    en["outcome_label"] = en.final_result.map({"Withdrawn": "W", "Fail": "Fail", "Pass": "Pass", "Distinction": "Distinction"})
    en["prior_attempts"] = en.num_of_prev_attempts.astype(float)
    en["studied_credits"] = en.studied_credits.astype(float)
    en["highest_education_level"] = en.highest_education.map(EDU_ORDER).astype(float)
    en = _with_final_mark(en, ass, sa, notes)

    students = (en.sort_values("code_presentation").groupby("student_id").tail(1)[["student_id"]]
                .assign(admission_score=np.nan, entry_term_id=""))
    audit = (en.sort_values("code_presentation").groupby("student_id").tail(1)
             [["student_id", "gender", "age_band", "disability", "imd_band", "region"]].copy())
    audit["imd_band"] = audit.imd_band.fillna("Unknown")

    assessments = _assessments(ass, offerings, notes)
    results = _results(sa, ass, en)

    activity = _weekly_activity(d, vle, set(en.enrollment_id))

    enrollments = en[["enrollment_id", "student_id", "offering_id", "registration_day", "withdrawal_day", "outcome_label",
                      "final_mark", "prior_attempts", "studied_credits", "highest_education_level"]].reset_index(drop=True)
    tables = {"students": students.reset_index(drop=True), "terms": terms, "offerings": offerings,
              "enrollments": enrollments, "assessments": assessments, "assessment_results": results.reset_index(drop=True),
              "activity": activity, "audit_attributes": audit.reset_index(drop=True)}
    if directory is None:  # only the default raw folder is cached; fixture runs never touch the real cache
        cache.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(cache / f"{name}.parquet", index=False)
        (cache / "notes.txt").write_text("\n".join(notes), encoding="utf-8")
        write_cache_stamp(cache, CACHE_VERSION)
    return _bundle(tables, notes)


def _with_final_mark(en: pd.DataFrame, ass: pd.DataFrame, sa: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Coursework score proxy: weighted TMA/CMA mean over the whole presentation, unsubmitted counted as 0."""
    cw = ass[ass.assessment_type != "Exam"][["id_assessment", "code_module", "code_presentation", "weight"]]
    tot_w = cw.groupby(["code_module", "code_presentation"]).weight.sum().rename("tot_w")
    sc = sa.merge(cw, on="id_assessment")
    sc["ws"] = sc.weight * sc.score.fillna(0)
    proxy = sc.groupby(["code_module", "code_presentation", "id_student"]).ws.sum().rename("ws").reset_index()
    proxy = proxy.merge(tot_w.reset_index(), on=["code_module", "code_presentation"])
    proxy = proxy[proxy.tot_w > 0]
    proxy["final_mark"] = proxy.ws / proxy.tot_w
    en = en.merge(proxy[["code_module", "code_presentation", "id_student", "final_mark"]],
                  on=["code_module", "code_presentation", "id_student"], how="left")
    cw_offerings = {f"{m}_{p}" for (m, p), w in tot_w.items() if w > 0}
    has_cw = en.offering_id.isin(cw_offerings)
    en.loc[has_cw & en.final_mark.isna() & ~en.outcome_label.eq("W"), "final_mark"] = 0.0
    en.loc[en.outcome_label.eq("W"), "final_mark"] = np.nan
    no_cw = sorted(en.loc[~has_cw, "offering_id"].unique())
    if no_cw:
        notes.append("Coursework score proxy undefined (all coursework weight 0) for: " + ", ".join(no_cw))
    return en


def _assessments(ass: pd.DataFrame, offerings: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    assessments = pd.DataFrame({
        "assessment_id": ass.id_assessment.astype(str), "offering_id": ass.code_module + "_" + ass.code_presentation,
        "kind": ass.assessment_type, "due_day": ass.date.astype(float), "weight": ass.weight.astype(float),
        "is_final_exam": ass.assessment_type.eq("Exam")})
    length = offerings.set_index("offering_id").length_days
    miss_due = assessments.due_day.isna()
    assessments.loc[miss_due, "due_day"] = assessments.loc[miss_due, "offering_id"].map(length)
    if miss_due.any():
        notes.append(f"{int(miss_due.sum())} assessment(s) without a date were placed at the end of the presentation (dataset documentation: final exams take place in the last week).")
    return assessments


def _results(sa: pd.DataFrame, ass: pd.DataFrame, en: pd.DataFrame) -> pd.DataFrame:
    sa = sa.merge(ass[["id_assessment", "code_module", "code_presentation"]], on="id_assessment")
    sa["enrollment_id"] = _eid(sa.code_module, sa.code_presentation, sa.id_student)
    sa = sa[sa.enrollment_id.isin(set(en.enrollment_id))]
    return pd.DataFrame({"enrollment_id": sa.enrollment_id, "assessment_id": sa.id_assessment.astype(str),
                         "submitted_day": sa.date_submitted.astype(float), "score": sa.score.astype(float),
                         "is_banked": sa.is_banked.astype(float)})


# ------------------------------------------------------------------ literature replica (benchmark only)
REPLICA_CACHE_VERSION = "r1"
PROTECTED = ["gender", "region", "imd_band", "age_band", "disability"]


def build_replica(directory: Path | None = None, max_day: int = 60, use_cache: bool = True) -> DatasetBundle:
    """OULAD exactly as published studies use it, for the literature replica (studentpred.replica) only.

    Differences from build(): all 32,593 enrolments are kept (no row is dropped for a missing registration or
    unregistration date); `unregistration_day` holds the raw date_unregistration for every row, whatever its
    final result, so each paper's own exclusion rule can be applied; the five protected attributes are kept per
    enrolment (studentInfo values) for benchmark-only comparison rows; and VLE activity is DAILY (not weekly) up
    to `max_day`, so day-level cut-offs such as 'date <= 28' are exact. Never used by training or the dashboard.
    """
    d = directory or raw_dir()
    use_cache = use_cache and directory is None
    miss = missing_files(d)
    if miss:
        raise FileNotFoundError("OULAD files not found in " + str(d) + ": " + ", ".join(miss))
    version = f"{REPLICA_CACHE_VERSION}-maxday{max_day}"
    cache = paths.PROCESSED_DIR / "oulad_replica"
    if use_cache and (cache / "enrollments.parquet").exists() and cache_is_current(cache, version):
        tables = {p.stem: pd.read_parquet(p) for p in cache.glob("*.parquet")}
        return _replica_bundle(tables)
    notes: list[str] = []
    courses = pd.read_csv(d / "courses.csv", na_values=["?"])
    info = pd.read_csv(d / "studentInfo.csv", na_values=["?"])
    reg = pd.read_csv(d / "studentRegistration.csv", na_values=["?"])
    ass = pd.read_csv(d / "assessments.csv", na_values=["?"])
    sa = pd.read_csv(d / "studentAssessment.csv", na_values=["?"])
    vle = pd.read_csv(d / "vle.csv", na_values=["?"])
    terms = pd.DataFrame({"term_id": TERM_ORDER, "term_order": range(len(TERM_ORDER)),
                          "label": ["Feb 2013 (2013B)", "Oct 2013 (2013J)", "Feb 2014 (2014B)", "Oct 2014 (2014J)"]})
    offerings = pd.DataFrame({
        "offering_id": courses.code_module + "_" + courses.code_presentation,
        "course_id": courses.code_module, "term_id": courses.code_presentation,
        "credits": np.nan, "length_days": courses.module_presentation_length.astype(float), "start_date": ""})
    en = info.merge(reg, on=["code_module", "code_presentation", "id_student"], how="left")
    en["enrollment_id"] = _eid(en.code_module, en.code_presentation, en.id_student)
    en["offering_id"] = en.code_module + "_" + en.code_presentation
    en["student_id"] = en.id_student.astype(str)
    wd = en.final_result.eq("Withdrawn")
    en["registration_day"] = en.date_registration.astype(float)
    en["withdrawal_day"] = np.where(wd, en.date_unregistration, np.nan).astype(float)
    en["unregistration_day"] = en.date_unregistration.astype(float)
    en["outcome_label"] = en.final_result.map({"Withdrawn": "W", "Fail": "Fail", "Pass": "Pass", "Distinction": "Distinction"})
    en["prior_attempts"] = en.num_of_prev_attempts.astype(float)
    en["studied_credits"] = en.studied_credits.astype(float)
    en["highest_education_level"] = en.highest_education.map(EDU_ORDER).astype(float)
    en["imd_band"] = en.imd_band.fillna("Unknown")
    for col in PROTECTED:
        en[col] = en[col].astype(str)
    en = _with_final_mark(en, ass, sa, notes)
    students = (en.sort_values("code_presentation").groupby("student_id").tail(1)[["student_id"]]
                .assign(admission_score=np.nan, entry_term_id=""))
    tables = {"students": students.reset_index(drop=True), "terms": terms, "offerings": offerings,
              "enrollments": en[["enrollment_id", "student_id", "offering_id", "registration_day", "withdrawal_day",
                                 "unregistration_day", "outcome_label", "final_mark", "prior_attempts", "studied_credits",
                                 "highest_education_level"] + PROTECTED].reset_index(drop=True),
              "assessments": _assessments(ass, offerings, notes), "assessment_results": _results(sa, ass, en).reset_index(drop=True),
              "activity": _daily_activity(d, vle, set(en.enrollment_id), max_day)}
    if directory is None:
        cache.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(cache / f"{name}.parquet", index=False)
        write_cache_stamp(cache, version)
    return _replica_bundle(tables)


def _replica_bundle(tables: dict[str, pd.DataFrame]) -> DatasetBundle:
    b = _bundle(tables, [])
    return dataclasses.replace(
        b, dataset_version="OULAD 2017 release (UCI id 349), literature-replica population (all 32,593 enrolments, daily VLE)",
        notes=["Literature replica: all enrolments, daily VLE, protected attributes kept for benchmark-only rows. "
               "Not used by the tool."])


def _daily_activity(d: Path, vle: pd.DataFrame, keep_ids: set[str], max_day: int) -> pd.DataFrame:
    """Daily VLE clicks per enrolment and activity type up to `max_day` (pre-start days keep their negative day),
    plus one '_active_days' row per active day."""
    sv = pd.read_csv(d / "studentVle.csv", na_values=["?"], dtype={"code_module": "category", "code_presentation": "category",
                                                   "id_student": "int32", "id_site": "int32", "date": "int16",
                                                   "sum_click": "int32"})
    sv = sv[sv.date <= max_day]
    site_type = vle.set_index("id_site").activity_type
    sub = sv.id_site.map(site_type).astype("object")
    sub = sub.where(sub.isin(TOP_SUBTYPES), "other")
    sv = sv.assign(subtype=pd.Categorical(sub))
    keys = ["code_module", "code_presentation", "id_student", "date"]
    clicks = sv.groupby(keys + ["subtype"], observed=True).sum_click.sum().reset_index().rename(columns={"sum_click": "value"})
    days = sv.groupby(keys, observed=True).size().rename("value").reset_index()
    days["value"] = 1
    days["subtype"] = "_active_days"
    out = pd.concat([clicks, days], ignore_index=True)
    out["enrollment_id"] = _eid(out.code_module, out.code_presentation, out.id_student)
    out = out[out.enrollment_id.isin(keep_ids)]
    out["day"] = out.date.astype(float)
    out["channel"] = "lms"
    return out[["enrollment_id", "day", "channel", "subtype", "value"]].astype(
        {"subtype": "object", "value": "float64"}).reset_index(drop=True)


def _weekly_activity(d: Path, vle: pd.DataFrame, keep_ids: set[str]) -> pd.DataFrame:
    """Aggregate daily VLE clicks into teaching weeks (week 0 = all pre-start days, stored as day -1;
    week w>=1 stored at its last day 7w-1). Windows end on week boundaries, so cut-offs at week ends
    remain exact. Also records active days per week."""
    sv = pd.read_csv(d / "studentVle.csv", na_values=["?"], dtype={"code_module": "category", "code_presentation": "category",
                                                   "id_student": "int32", "id_site": "int32", "date": "int16",
                                                   "sum_click": "int32"})
    site_type = vle.set_index("id_site").activity_type
    sub = sv.id_site.map(site_type).astype("object")
    sub = sub.where(sub.isin(TOP_SUBTYPES), "other")
    sv["subtype"] = pd.Categorical(sub)
    sv["week"] = np.where(sv.date < 0, 0, sv.date // 7 + 1).astype("int16")
    keys = ["code_module", "code_presentation", "id_student", "week"]
    clicks = sv.groupby(keys + ["subtype"], observed=True).sum_click.sum().reset_index()
    days = sv.groupby(keys, observed=True).date.nunique().rename("value").reset_index()
    days["subtype"] = "_active_days"
    clicks = clicks.rename(columns={"sum_click": "value"})
    out = pd.concat([clicks, days], ignore_index=True)
    out["enrollment_id"] = _eid(out.code_module, out.code_presentation, out.id_student)
    out = out[out.enrollment_id.isin(keep_ids)]
    out["day"] = np.where(out.week == 0, -1, out.week.astype(int) * 7 - 1).astype(float)
    out["channel"] = "lms"
    return out[["enrollment_id", "day", "channel", "subtype", "value"]].astype(
        {"subtype": "object", "value": "float64"}).reset_index(drop=True)


def _bundle(tables: dict[str, pd.DataFrame], notes: list[str]) -> DatasetBundle:
    # Exam period starts on the (earliest) exam date; undated exams sit at the end of the presentation.
    off = tables["offerings"].copy()
    ass = tables["assessments"]
    exam_day = ass[ass.is_final_exam.astype(bool)].groupby("offering_id").due_day.min()
    off["exam_start_day"] = off.offering_id.map(exam_day).fillna(off.length_days).astype(float)
    tables = {**tables, "offerings": off}
    targets = {
        "term_gpa": TargetSupport(False, "unsupported", "", "OULAD has no GPA or grade points; not supported by this dataset."),
        "letter": TargetSupport(True, "proxy", "PROXY: OULAD final_result on the ordered scale Fail < Pass < Distinction, "
                                "conditional on the student not withdrawing. Not a letter grade."),
        "risk_fw": TargetSupport(True, "true", "final_result Fail, or Withdrawn with an unregistration date after the checkpoint cut-off."),
        "risk_gpa": TargetSupport(False, "unsupported", "", "OULAD has no GPA; not supported by this dataset."),
        "score_proxy": TargetSupport(True, "proxy", "PROXY: final weighted coursework score (TMA/CMA, 0-100, unsubmitted = 0). "
                                     "Not a GPA and excludes the exam."),
    }
    ctx = [FeatureInfo("prior_attempts", "Number of previous attempts at this module (known at registration).", "prior"),
           FeatureInfo("studied_credits", "Total credits the student is studying (known at registration).", "context"),
           FeatureInfo("highest_education_level", "Highest prior education, ordinal 0 (none) to 4 (postgraduate).", "prior")]
    return DatasetBundle(
        dataset_id="oulad", dataset_version="OULAD 2017 release (UCI id 349)", mode="public", is_synthetic=False,
        provenance="Open University (UK) Learning Analytics Dataset, 2013-2014 presentations, distance learning.",
        licence="CC BY 4.0 (Kuzilek, Hlosta & Zdrahal 2017). Raw data stay in data/raw and are not redistributed.",
        tables=tables,
        outcome_scale=OutcomeScale(labels=["Fail", "Pass", "Distinction"], failing_labels=["Fail"], kind="proxy",
                                   name="OULAD final result (proxy)", description="Fail < Pass < Distinction; Withdrawn handled as a separate event."),
        targets=targets, term_split={"train": ["2013B", "2013J"], "calibration": ["2014B"], "test": ["2014J"]},
        activity_subtypes=TOP_SUBTYPES + ["other"], context_features=ctx,
        calendar_note="OU presentations run about 9 months (234-269 days). Checkpoint weeks are absolute weeks from the presentation start, so W16 covers roughly the first 40% of a presentation. "
                      "Tutor-marked (TMA) scores become visible 14 days after submission (assumed marking turnaround); computer-marked (CMA) scores immediately.",
        withdrawal_deadline_week=None, has_attendance=False, score_release_lag_days=dict(RELEASE_LAG_DAYS),
        notes=notes + ["Public-data demonstration: OULAD outcomes are not AURAK GPA or letter grades."],
    )
