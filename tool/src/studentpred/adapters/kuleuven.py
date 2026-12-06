"""KU Leuven ALPACAS de-identified dataset adapter (external check).

Source: Tiukhova, Van Landuyt, Baesens & Snoeck (2026), Scientific Data 13:548; data on Zenodo
(doi:10.5281/zenodo.17087849), dataset licence CC BY 4.0. Download with
`python -m studentpred download kuleuven` (user-approved) into data/raw/kuleuven/.

Mapping decisions (explicit):
* One offering per course and academic year: Accountancy = semester 1, Global Economics = semester 2.
  The two 2020-21 Global Economics LMS pages ("Global economics 1/2") are merged into one offering.
* USER_ID values are small integers re-used in every course and year. They do NOT identify the same
  student across the two courses: within a year, the first-attempt results of an ID in Accountancy and in
  Global Economics are uncorrelated (audit of 21 Oct 2026: fail r = -0.005 to 0.056, grade r ~ 0.00),
  whereas the same person's results in two first-year courses would be strongly related. Students are
  therefore namespaced by year AND course ("1819_ACC_129"), and no cross-course prior record is built.
  The build recomputes this check and records it in the dataset notes. LINK_COURSES_BY_ID re-enables the
  old linkage only if the dataset authors confirm that IDs are shared.
* Exam period: each course's first exam week (course_info.json "exam_weeks") becomes offerings.exam_start_day,
  and feature cut-offs stop the day before it, so no checkpoint uses exam-period activity.
* Outcome = FIRST-ATTEMPT exam grade bin (January for Accountancy, June for Global Economics), on the
  ordered PROXY scale Fail(0-6) < Able to Push(7-9) < Borderline(10-12) < Pass(13-15) < Excellent(16-20).
  "No grade" at the first attempt is mapped to "X" = absent: counts as a risk event, has no grade.
  Risk event = not passing at the first attempt (grade below 10/20 or absent). No withdrawal data exist.
* Time: log TIMESTAMPs (local Belgian time, timezone-naive) are converted to local dates, then to day
  offsets from the official course start date in course_info.json. df_consumption has no timestamps and
  is NOT used (it could not be placed before a cut-off).
* Registration dates are not provided; every student is assumed registered before teaching starts.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..schema import DatasetBundle, OutcomeScale, TargetSupport
from . import cache_is_current, write_cache_stamp

CACHE_VERSION = "2"  # 2: per-course student IDs and exam_start_day (21 Oct 2026)
LINK_COURSES_BY_ID = False  # see module docstring: IDs do not link the same student across courses
YEARS = ["1819", "1920", "2021"]
COURSE_MAP = {"Accountancy": "ACC", "Global economics": "GE", "Global economics 1": "GE", "Global economics 2": "GE"}
INFO_NAME = {"ACC": "Accountancy", "GE": "Global economics"}
SEMESTER = {"ACC": 1, "GE": 2}
FIRST_ATTEMPT_COL = {"ACC": "SCORE_CATEGORY_JANUARY", "GE": "SCORE_CATEGORY_JUNE"}
LABELS = ["Fail", "Able to Push", "Borderline", "Pass", "Excellent"]
CONTENT_SUBTYPE = {"Course Material": "material", "Forum": "forum_view", "Course Main Page": "main_page",
                   "Assessments": "assessment_page", "Grades": "grades_page", "Other": "other"}
SUBTYPES = ["material", "forum_view", "main_page", "assessment_page", "grades_page", "other", "forum_post"]


def raw_dir() -> Path:
    return paths.RAW_DIR / "kuleuven"


def _iso_week_monday(label: str) -> pd.Timestamp:
    """'Week 52 of 2018' -> Monday of that ISO week."""
    m = re.fullmatch(r"\s*Week\s+(\d+)\s+of\s+(\d{4})\s*", label)
    if not m:
        raise ValueError(f"KU Leuven course_info.json: unexpected exam week label {label!r}")
    return pd.Timestamp(dt.date.fromisocalendar(int(m.group(2)), int(m.group(1)), 1))


def _student_id(year: str, course: pd.Series, uid: pd.Series) -> pd.Series:
    if LINK_COURSES_BY_ID:
        return year + "_" + uid.astype(str)
    return year + "_" + course + "_" + uid.astype(str)


def missing_files(directory: Path | None = None) -> list[str]:
    d = directory or raw_dir()
    need = ["course_info.json"] + [f"dataset/{y}_{t}" for y in YEARS for t in
                                   ("course_participation.xlsx", "course_content.xlsx", "df_contribution.xlsx", "log_activity.csv")]
    return [f for f in need if not (d / f).exists()]


def build(directory: Path | None = None, use_cache: bool = True) -> DatasetBundle:
    d = directory or raw_dir()
    use_cache = use_cache and directory is None
    miss = missing_files(d)
    if miss:
        raise FileNotFoundError("KU Leuven files not found in " + str(d) + ": " + ", ".join(miss[:5])
                                + ". Run `python -m studentpred download kuleuven` or see README 'Data access'.")
    cache = paths.PROCESSED_DIR / "kuleuven"
    if use_cache and (cache / "enrollments.parquet").exists() and cache_is_current(cache, CACHE_VERSION):
        tables = {p.stem: pd.read_parquet(p) for p in cache.glob("*.parquet")}
        cached_notes = (cache / "notes.txt").read_text(encoding="utf-8").splitlines() if (cache / "notes.txt").exists() else []
        return _bundle(tables, cached_notes)

    info = json.loads((d / "course_info.json").read_text(encoding="utf-8"))
    notes: list[str] = []
    term_rows, off_rows, en_frames, act_frames = [], [], [], []
    order = 0
    for y in YEARS:
        for course in ("ACC", "GE"):
            ci = info[y][INFO_NAME[course]]
            start = pd.Timestamp(*ci["course_start"])
            finish = pd.Timestamp(*ci["course_finish"])
            term_id = f"{y}-S{SEMESTER[course]}"
            term_rows.append({"term_id": term_id, "term_order": order,
                              "label": f"20{y[:2]}-{y[2:]} semester {SEMESTER[course]}"})
            order += 1
            exam_start = min(_iso_week_monday(w) for w in ci["exam_weeks"])
            off_rows.append({"offering_id": f"{course}_{y}", "course_id": course, "term_id": term_id, "credits": np.nan,
                             "length_days": float((finish - start).days + 1), "start_date": start.date().isoformat(),
                             "exam_start_day": float((exam_start - start).days)})

        part = pd.read_excel(d / "dataset" / f"{y}_course_participation.xlsx")
        part["course"] = part.COURSE_ID.map(COURSE_MAP)
        if part.course.isna().any():
            raise ValueError(f"KU Leuven {y}: unexpected COURSE_ID values {sorted(part.loc[part.course.isna(), 'COURSE_ID'].unique())}")
        dup = part.duplicated(["course", "USER_ID"])
        if dup.any():
            notes.append(f"{y}: {int(dup.sum())} duplicate course participation rows (merged LMS pages) dropped.")
            part = part[~dup]
        cat = np.where(part.course.eq("ACC"), part[FIRST_ATTEMPT_COL["ACC"]], part[FIRST_ATTEMPT_COL["GE"]])
        lab = pd.Series(cat, index=part.index).replace({"No grade": "X"})
        expected_pass = lab.isin(["Borderline", "Pass", "Excellent"]).astype(int)
        mismatch = int((expected_pass != part.PASSED_FIRST_ATTEMPT).sum())
        if mismatch:
            notes.append(f"{y}: {mismatch} rows where the first-attempt grade bin and PASSED_FIRST_ATTEMPT disagree; the grade bin is used.")
        # Cross-course ID check: if a USER_ID were the same person in both courses, failing one course would go
        # with failing the other. Record the correlation so the linkage decision stays traceable.
        fails = pd.DataFrame({"course": part.course.values, "uid": part.USER_ID.values,
                              "fail": lab.isin(["Fail", "Able to Push", "X"]).astype(int).values})
        shared = fails.pivot_table(index="uid", columns="course", values="fail", aggfunc="first").dropna()
        if {"ACC", "GE"} <= set(shared.columns) and len(shared) > 30 and shared.ACC.nunique() > 1 and shared.GE.nunique() > 1:
            r = float(np.corrcoef(shared.ACC, shared.GE)[0, 1])
            notes.append(f"{y}: {len(shared)} USER_IDs occur in both courses; their first-attempt fail flags correlate at r = {r:.3f}, "
                         "so IDs are " + ("linked across courses (LINK_COURSES_BY_ID = True)." if LINK_COURSES_BY_ID else
                                          "treated as separate students in each course (no cross-course prior)."))
        en_frames.append(pd.DataFrame({
            "enrollment_id": part.course + "_" + y + "_" + part.USER_ID.astype(str),
            "student_id": _student_id(y, part.course, part.USER_ID), "offering_id": part.course + "_" + y,
            "registration_day": -1.0, "withdrawal_day": np.nan, "outcome_label": lab.values, "final_mark": np.nan}))

        # activity: log clicks + forum posts, aggregated per teaching week
        content = pd.read_excel(d / "dataset" / f"{y}_course_content.xlsx")
        content["course"] = content.COURSE_ID.map(COURSE_MAP)
        ctype = content.drop_duplicates(["course", "CONTENT_ID"]).set_index(["course", "CONTENT_ID"]).CONTENT_TYPE
        starts = {c: pd.Timestamp(*info[y][INFO_NAME[c]]["course_start"]) for c in ("ACC", "GE")}
        parts = []
        for ch in pd.read_csv(d / "dataset" / f"{y}_log_activity.csv",
                              usecols=["COURSE_ID", "USER_ID", "CONTENT_ID", "SESSION_ID", "TIMESTAMP"], chunksize=2_000_000):
            ch["course"] = ch.COURSE_ID.map(COURSE_MAP)
            ch = ch[ch.course.notna()]
            ts = pd.to_datetime(ch.TIMESTAMP, errors="coerce")
            if ts.isna().any():
                notes.append(f"{y}: {int(ts.isna().sum())} log rows with malformed timestamps dropped.")
            ch = ch[ts.notna()]
            date = ts[ts.notna()].dt.normalize()
            ch["day"] = (date - ch.course.map(starts)).dt.days
            ch["subtype"] = pd.MultiIndex.from_arrays([ch.course, ch.CONTENT_ID]).map(ctype).map(CONTENT_SUBTYPE).fillna("other")
            ch["week"] = np.where(ch.day < 0, 0, ch.day // 7 + 1)
            g = ch.groupby(["course", "USER_ID", "week", "subtype"]).size().rename("value").reset_index()
            days = ch[["course", "USER_ID", "week", "day"]].drop_duplicates()
            parts.append((g, days))
        clicks = pd.concat([p[0] for p in parts]).groupby(["course", "USER_ID", "week", "subtype"]).value.sum().reset_index()
        dd = (pd.concat([p[1] for p in parts]).drop_duplicates().groupby(["course", "USER_ID", "week"]).size()
              .rename("value").reset_index().assign(subtype="_active_days"))
        posts = pd.read_excel(d / "dataset" / f"{y}_df_contribution.xlsx")
        posts["course"] = posts.COURSE_ID.map(COURSE_MAP)
        posts = posts[posts.course.notna()]
        pday = (pd.to_datetime(posts.DTCREATED).dt.normalize() - posts.course.map(starts)).dt.days
        posts["week"] = np.where(pday < 0, 0, pday // 7 + 1)
        pp = posts.groupby(["course", "USER_ID", "week"]).size().rename("value").reset_index().assign(subtype="forum_post")
        act = pd.concat([clicks, dd, pp], ignore_index=True)
        act["enrollment_id"] = act.course + "_" + y + "_" + act.USER_ID.astype(str)
        act["day"] = np.where(act.week == 0, -1, act.week.astype(int) * 7 - 1).astype(float)
        act["channel"] = "lms"
        act_frames.append(act[["enrollment_id", "day", "channel", "subtype", "value"]])

    enrollments = pd.concat(en_frames, ignore_index=True)
    activity = pd.concat(act_frames, ignore_index=True)
    keep = activity.enrollment_id.isin(set(enrollments.enrollment_id))
    if (~keep).any():
        notes.append(f"{int((~keep).sum())} weekly activity rows from users without a participation record were dropped.")
    activity = activity[keep].astype({"value": "float64", "subtype": "object"}).reset_index(drop=True)
    students = pd.DataFrame({"student_id": sorted(enrollments.student_id.unique())}).assign(admission_score=np.nan, entry_term_id="")
    tables = {"students": students, "terms": pd.DataFrame(term_rows), "offerings": pd.DataFrame(off_rows),
              "enrollments": enrollments, "activity": activity}
    if directory is None:  # only the default raw folder is cached; fixture runs never touch the real cache
        cache.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(cache / f"{name}.parquet", index=False)
        (cache / "notes.txt").write_text("\n".join(notes), encoding="utf-8")
        write_cache_stamp(cache, CACHE_VERSION)
    return _bundle(tables, notes)


def _bundle(tables: dict[str, pd.DataFrame], notes: list[str]) -> DatasetBundle:
    targets = {
        "term_gpa": TargetSupport(False, "unsupported", "", "KU Leuven data contain binned course exam grades only; no GPA."),
        "letter": TargetSupport(True, "proxy", "PROXY: first-attempt exam grade bin, Fail(0-6) < Able to Push(7-9) < "
                                "Borderline(10-12) < Pass(13-15) < Excellent(16-20), among students who sat the exam."),
        "risk_fw": TargetSupport(True, "proxy", "Not passing the course at the first exam attempt (grade below 10/20 or absent). "
                                 "No withdrawal records exist in this dataset."),
        "risk_gpa": TargetSupport(False, "unsupported", "", "No GPA in this dataset."),
        "score_proxy": TargetSupport(False, "unsupported", "", "Exam grades are released only as bins."),
    }
    return DatasetBundle(
        dataset_id="kuleuven", dataset_version="Zenodo 17087849 v1", mode="public", is_synthetic=False,
        provenance="KU Leuven (Belgium) first-year Accountancy and Global Economics, 2018-19 to 2020-21, blended learning.",
        licence="Dataset CC BY 4.0 (Zenodo); article CC BY-NC-ND 4.0. Raw data are not redistributed.",
        tables=tables,
        outcome_scale=OutcomeScale(labels=LABELS, failing_labels=["Fail", "Able to Push"], kind="proxy",
                                   name="KU Leuven first-attempt grade bin (proxy)", absent_fail_labels=["X"],
                                   description="Ordered exam grade bins on the Belgian 0-20 scale; pass = 10."),
        targets=targets,
        term_split={"train": ["1819-S1", "1819-S2"], "calibration": ["1920-S1", "1920-S2"], "test": ["2021-S1", "2021-S2"]},
        activity_subtypes=SUBTYPES, has_attendance=False, withdrawal_deadline_week=None,
        calendar_note="Weeks are counted from each course's official start date (course_info.json). Global Economics spans 15 calendar weeks including the Easter break; "
                      "Accountancy exams start in week 14, Global Economics exams in week 16. Feature cut-offs stop the day before each course's exam period, "
                      "so the Accountancy week-16 checkpoint uses data up to the end of week 13.",
        notes=notes + ["External check only: KU Leuven outcomes are binned exam grades, not AURAK GPA or letter grades.",
                       "2020-21 was taught online during COVID-19 (deliberate distribution-shift test)."],
    )
