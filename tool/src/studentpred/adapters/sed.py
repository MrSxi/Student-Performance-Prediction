"""Student Engagement Dataset (SED) adapter, Universiti Malaya (external check with real letter grades and marks).

Source: Kassim, Azizul & Ahmad Fuaad (2025), "Student engagement dataset (SED): An online learning activity
dataset", IEEE Access 13:23607-23617. Data: https://github.com/shahreeza-kassim/SED (BSD-3-Clause); the activity
log Student_log.csv (~811 MB) is linked from Student_log/README.md (Google Drive). Download with
`python -m studentpred download sed` into data/raw/sed/. Raw files are not redistributed with this project.

Mapping decisions (explicit):
* One semester only (the log runs 18 Feb - 29 Jun 2019). There is no earlier term, so no prior record or course
  history exists, and the evaluation holds out WHOLE COURSES (train / calibration / test courses, stratified by
  faculty) instead of later terms. Students take courses in several splits at the same time; their outcomes in
  other courses are never features.
* Calendar (inferred from the log, see SEMESTER notes below; UM's 2018-19 fact sheet: "14 weeks of classes and
  3 weeks for the exams"): day 0 = Mon 18 Feb 2019; mid-semester break 15-21 Apr (activity halves); 14 teaching
  weeks end Sun 2 Jun; week of 3 Jun is a holiday week (Hari Raya Aidilfitri, activity halves); final exams
  10-29 Jun, so exam_start_day = 112 and every checkpoint uses evidence before it.
* Time zone: timecreated is UTC (activity peaks 01:00-07:00 and bottoms out 17:00-22:00, i.e. daytime and night in
  Malaysia). Timestamps are shifted to Malaysia time (UTC+8) before taking dates.
* Outcome = "actual grade" on UM's 12-grade scale (F < D < D+ < C- < C < C+ < B- < B < B+ < A- < A < A+), a REAL
  grade on another institution's scale (kind "external"; it is not the AURAK scale). Risk event = F.
  "formatted agreed mark" (0-100) is the mark target. Rows with a non-letter outcome (P, S, U, CN, I, R, missing)
  are excluded from every target; withdrawals (W, W1, W2, WP) are excluded because SED records no withdrawal date,
  so they cannot be placed before or after a checkpoint. Counts are written to the dataset notes.
* Features: LMS activity only (no assessment scores, attendance, demographics or prior GPA in SED). Grading events
  (component core, action graded) are dropped: they record a teacher's action and can carry the outcome.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from ..schema import DatasetBundle, OutcomeScale, TargetSupport
from . import cache_is_current, write_cache_stamp

CACHE_VERSION = "1"
REQUIRED_FILES = ["Student_grade_detailed.csv", "Student_log.csv"]
LETTERS = ["F", "D", "D+", "C-", "C", "C+", "B-", "B", "B+", "A-", "A", "A+"]  # lowest first
WITHDRAWAL_CODES = {"W", "W1", "W2", "WP"}
TERM_ID = "UM-2018-19-S2"
SEMESTER_START = pd.Timestamp(2019, 2, 18)  # Monday; first day in the log
LOCAL_OFFSET = pd.Timedelta(hours=8)  # timecreated is UTC; Malaysia is UTC+8
EXAM_START_DAY = 112.0  # Mon 10 Jun 2019 (after 14 teaching weeks, a mid-semester break week and a holiday week)
LENGTH_DAYS = 133.0  # 18 Feb - 30 Jun 2019, including the three exam weeks
SPLIT_SHARES = (0.6, 0.2, 0.2)  # share of letter-graded enrollments per split (train, calibration, test)
SPLIT_SEED = 2019


def raw_dir() -> Path:
    return paths.RAW_DIR / "sed"


def missing_files(directory: Path | None = None) -> list[str]:
    d = directory or raw_dir()
    return [f for f in REQUIRED_FILES if not (d / f).exists()]


def subtype(component: pd.Series, action: pd.Series, target: pd.Series) -> pd.Series:
    """Map Moodle component/action/target to a small set of activity types. 'grading' rows are dropped later."""
    c, a, t = component.astype(str), action.astype(str), target.astype(str)
    out = pd.Series("other", index=component.index, dtype=object)
    out[(c == "core") & (a == "viewed") & (t == "course")] = "course_view"
    out[c.isin(["mod_resource", "mod_folder", "mod_url", "mod_page", "mod_book"])] = "resource"
    out[c == "mod_assign"] = "assign_view"
    out[((c == "mod_assign") & (a == "submitted")) | (c.str.startswith("assignsubmission") & a.isin(["uploaded", "created"]))
        | ((c == "mod_turnitintooltwo") & (a == "add"))] = "assign_submit"
    out[c == "mod_quiz"] = "quiz_view"
    out[(c == "mod_quiz") & a.isin(["started", "submitted"])] = "quiz_attempt"
    out[c == "mod_forum"] = "forum_view"
    out[(c == "mod_forum") & a.isin(["created", "uploaded", "posted"])] = "forum_post"
    out[(c == "core") & (a == "graded")] = "grading"
    return out


SUBTYPES = ["course_view", "resource", "assign_view", "assign_submit", "quiz_view", "quiz_attempt", "forum_view", "forum_post", "other"]


def course_split(courses: pd.DataFrame, shares=SPLIT_SHARES, seed: int = SPLIT_SEED) -> dict[str, list[str]]:
    """Deterministic course-level split, stratified by faculty: within each faculty, courses are shuffled and
    assigned to train / calibration / test until each split holds its share of the faculty's enrollments."""
    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {"train": [], "calibration": [], "test": []}
    edges = np.cumsum(shares)
    for _, grp in courses.sort_values(["faculty", "course_id"]).groupby("faculty", sort=True):
        g = grp.iloc[rng.permutation(len(grp))]
        cum = (g.n.cumsum() - g.n / 2) / g.n.sum()  # midpoint of each course's block of enrollments
        for cid, pos in zip(g.course_id, cum, strict=True):
            part = "train" if pos < edges[0] else ("calibration" if pos < edges[1] else "test")
            out[part].append(str(cid))
    return {k: sorted(v) for k, v in out.items()}


def build(directory: Path | None = None, use_cache: bool = True) -> DatasetBundle:
    d = directory or raw_dir()
    use_cache = use_cache and directory is None
    miss = missing_files(d)
    if miss:
        raise FileNotFoundError("SED files not found in " + str(d) + ": " + ", ".join(miss)
                                + ". Run `python -m studentpred download sed` or see README 'Public datasets'.")
    cache = paths.PROCESSED_DIR / "sed"
    if use_cache and (cache / "enrollments.parquet").exists() and cache_is_current(cache, CACHE_VERSION):
        tables = {p.stem: pd.read_parquet(p) for p in cache.glob("*.parquet")}
        cached_notes = (cache / "notes.txt").read_text(encoding="utf-8").splitlines() if (cache / "notes.txt").exists() else []
        return _bundle(tables, cached_notes)

    notes: list[str] = []
    g = pd.read_csv(d / "Student_grade_detailed.csv")
    g = g.rename(columns={"formatted agreed mark": "mark", "actual grade": "grade"})
    g["grade"] = g.grade.astype("string").fillna("").str.strip()
    n0 = len(g)
    wd = g.grade.isin(WITHDRAWAL_CODES)
    other = ~g.grade.isin(LETTERS) & ~wd
    notes.append(f"Excluded {int(wd.sum())} withdrawals (W, W1, W2, WP): SED has no withdrawal dates, so they cannot be placed at a checkpoint.")
    other_counts = g.loc[other, "grade"].replace("", "missing").value_counts().to_dict()
    notes.append(f"Excluded {int(other.sum())} enrollments with a non-letter outcome {other_counts} (pass/fail-type, incomplete or missing).")
    g = g[g.grade.isin(LETTERS)].copy()
    # data-quality check: does each letter match the band its mark implies (band floors as observed in the data)?
    floors = np.array([89.5, 79.5, 74.5, 69.5, 64.5, 59.5, 54.5, 49.5, 44.5, 39.5, 34.5, 0.0])
    implied = np.array(LETTERS[::-1])[np.argmax(g.mark.values[:, None] >= floors[None, :], axis=1)]
    match = float(np.mean(implied == g.grade.values))
    notes.append(f"{len(g)} of {n0} enrollments have a letter grade; {match:.1%} of them match the mark band implied by their mark "
                 "(A+ from 89.5, A 79.5, A- 74.5 ... D 34.5, F below). Letters are used as recorded.")
    g["course_id"] = "C" + g.courseid.astype(str)
    g["student_id"] = "U" + g.userid.astype(str)
    g["offering_id"] = g.course_id + "_" + TERM_ID
    g["enrollment_id"] = g.student_id + "_" + g.course_id

    courses = g.groupby("course_id").agg(faculty=("faculty", lambda s: s.mode().iat[0]), n=("userid", "size")).reset_index()
    g["faculty"] = g.course_id.map(courses.set_index("course_id").faculty)
    offerings = pd.DataFrame({"offering_id": courses.course_id + "_" + TERM_ID, "course_id": courses.course_id, "term_id": TERM_ID,
                              "credits": np.nan, "length_days": LENGTH_DAYS, "start_date": SEMESTER_START.date().isoformat(),
                              "exam_start_day": EXAM_START_DAY})
    enrollments = pd.DataFrame({"enrollment_id": g.enrollment_id, "student_id": g.student_id, "offering_id": g.offering_id,
                                "registration_day": -1.0, "withdrawal_day": np.nan, "outcome_label": g.grade.astype(str),
                                "final_mark": g.mark.astype(float), "faculty": g.faculty.astype(str)}).reset_index(drop=True)
    students = pd.DataFrame({"student_id": sorted(enrollments.student_id.unique())}).assign(admission_score=np.nan, entry_term_id=TERM_ID)
    terms = pd.DataFrame({"term_id": [TERM_ID], "term_order": [0], "label": ["Universiti Malaya 2018-19 semester II"]})

    activity, act_notes = _weekly_activity(d, set(zip(g.userid, g.courseid, strict=True)))
    notes += act_notes
    tables = {"students": students, "terms": terms, "offerings": offerings, "enrollments": enrollments, "activity": activity,
              "courses_meta": courses.assign(n=courses.n.astype(int))}
    if directory is None:
        cache.mkdir(parents=True, exist_ok=True)
        for name, df in tables.items():
            df.to_parquet(cache / f"{name}.parquet", index=False)
        (cache / "notes.txt").write_text("\n".join(notes), encoding="utf-8")
        write_cache_stamp(cache, CACHE_VERSION)
    return _bundle(tables, notes)


def _weekly_activity(d: Path, keep_pairs: set[tuple[int, int]]) -> tuple[pd.DataFrame, list[str]]:
    """Daily log -> weekly counts per enrollment and activity type (stored at the week's last day, 7w-1), plus active days."""
    parts, n_rows, n_grading, n_kept = [], 0, 0, 0
    keep = pd.MultiIndex.from_tuples(sorted(keep_pairs), names=["userid", "courseid"])
    for ch in pd.read_csv(d / "Student_log.csv", usecols=["component", "action", "target", "userid", "courseid", "timecreated"],
                          chunksize=2_000_000):
        n_rows += len(ch)
        ch = ch[pd.MultiIndex.from_arrays([ch.userid, ch.courseid]).isin(keep)]
        st = subtype(ch.component, ch.action, ch.target)
        n_grading += int((st == "grading").sum())
        ch = ch.assign(subtype=st.values)[st.values != "grading"]
        local = pd.to_datetime(ch.timecreated, errors="coerce") + LOCAL_OFFSET
        ch = ch[local.notna()]
        day = (local[local.notna()].dt.normalize() - SEMESTER_START).dt.days
        ch = ch.assign(day=day.values)
        n_kept += len(ch)
        ch["week"] = np.where(ch.day < 0, 0, ch.day // 7 + 1)
        counts = ch.groupby(["userid", "courseid", "week", "subtype"]).size().rename("value").reset_index()
        days = ch[["userid", "courseid", "week", "day"]].drop_duplicates()
        parts.append((counts, days))
    counts = pd.concat([p[0] for p in parts]).groupby(["userid", "courseid", "week", "subtype"]).value.sum().reset_index()
    active = (pd.concat([p[1] for p in parts]).drop_duplicates().groupby(["userid", "courseid", "week"]).size()
              .rename("value").reset_index().assign(subtype="_active_days"))
    act = pd.concat([counts, active], ignore_index=True)
    act["enrollment_id"] = "U" + act.userid.astype(str) + "_C" + act.courseid.astype(str)
    act["day"] = np.where(act.week == 0, -1, act.week.astype(int) * 7 - 1).astype(float)
    act["channel"] = "lms"
    notes = [f"Activity log: {n_rows:,} rows; {n_kept:,} belong to letter-graded enrollments and were kept; "
             f"{n_grading:,} grading events (teacher actions) were dropped. Timestamps were converted from UTC to Malaysia time."]
    return act[["enrollment_id", "day", "channel", "subtype", "value"]].astype({"value": "float64", "subtype": "object"}).reset_index(drop=True), notes


def _bundle(tables: dict[str, pd.DataFrame], notes: list[str]) -> DatasetBundle:
    meta = tables.pop("courses_meta", None)
    if meta is None:
        en = tables["enrollments"].merge(tables["offerings"][["offering_id", "course_id"]], on="offering_id")
        meta = en.groupby("course_id").agg(faculty=("faculty", "first"), n=("enrollment_id", "size")).reset_index()
    split = course_split(meta)
    targets = {
        "term_gpa": TargetSupport(False, "unsupported", "", "SED has one semester, no credits and no GPA records; not supported by this dataset."),
        "letter": TargetSupport(True, "external", "Final letter grade at Universiti Malaya (F < D < D+ < C- < C < C+ < B- < B < B+ < A- < A < A+). "
                                "Real grades, but on UM's scale, not AURAK's; withdrawals and non-letter outcomes excluded."),
        "risk_fw": TargetSupport(True, "external", "Final grade F at Universiti Malaya. Withdrawals are not included: SED has no withdrawal dates."),
        "risk_gpa": TargetSupport(False, "unsupported", "", "No GPA in this dataset."),
        "score_proxy": TargetSupport(True, "external", "Final course mark (0-100, 'formatted agreed mark') at Universiti Malaya. A real mark, not a proxy, "
                                     "but from another institution."),
    }
    return DatasetBundle(
        dataset_id="sed", dataset_version="SED GitHub main (grades) + Student_log.csv (Google Drive), retrieved 21 Oct 2026", mode="public",
        is_synthetic=False,
        provenance="Universiti Malaya (Malaysia) Moodle VLE, semester II 2018-19, all faculties; LMS activity with final marks and letter grades.",
        licence="BSD-3-Clause (Kassim, Azizul & Ahmad Fuaad 2025). Raw data stay in data/raw and are not redistributed.",
        tables=tables,
        outcome_scale=OutcomeScale(labels=LETTERS, failing_labels=["F"], kind="external", name="Universiti Malaya letter grade",
                                   description="12 ordered grades on UM's scale (not the AURAK scale)."),
        targets=targets, course_split=split, activity_subtypes=SUBTYPES, categorical_context=["faculty"],
        withdrawal_deadline_week=None, has_attendance=False,
        calendar_note="Weeks counted from Mon 18 Feb 2019. Mid-semester break in week 9 (15-21 Apr); 14 teaching weeks end 2 Jun; holiday week "
                      "3-9 Jun; final exams from 10 Jun (exam_start_day 112). Dates inferred from the activity log and UM's semester structure.",
        notes=notes + ["External check only: SED grades are Universiti Malaya grades, not AURAK GPA or letter grades.",
                       "Single semester: whole courses are held out for calibration and test; there is no later-term test."],
    )
