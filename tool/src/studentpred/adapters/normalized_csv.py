"""Loader for an institutional extract (e.g. a future, AUTHORISED AURAK extract) in the normalised schema.

Directory layout: one CSV per table (students.csv, terms.csv, offerings.csv, enrollments.csv,
assessments.csv, assessment_results.csv, activity.csv, term_records.csv, audit_attributes.csv).
Each "*_day" column may instead be supplied as a "*_date" ISO date column; dates are converted to
day offsets from offerings.start_date (local institution dates, no time zone). Letter grades in
enrollments.outcome_label must use the configured grading scale; "W" marks a withdrawal.

This module performs no authorisation check itself: `adapters.load_dataset("institutional", ...)`
refuses to load unless settings.institutional records an approval.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ..config import Settings
from ..schema import DatasetBundle, OutcomeScale, SchemaError, TargetSupport, days_from_dates

TABLES = ["students", "terms", "offerings", "enrollments", "assessments", "assessment_results", "activity",
          "term_records", "audit_attributes"]
DATE_COLUMNS = {"enrollments": [("registration_date", "registration_day"), ("withdrawal_date", "withdrawal_day")],
                "assessments": [("due_date", "due_day")],
                "assessment_results": [("submitted_date", "submitted_day"), ("released_date", "released_day")],
                "activity": [("date", "day")], "offerings": [("exam_start_date", "exam_start_day")]}


def load(directory: Path, settings: Settings, dataset_id: str = "institutional", version: str = "unversioned") -> DatasetBundle:
    directory = Path(directory)
    problems: list[str] = []
    tables: dict[str, pd.DataFrame] = {}
    for t in TABLES:
        f = directory / f"{t}.csv"
        if not f.exists():
            continue
        if f.stat().st_size == 0:
            problems.append(f"{t}.csv is empty")
            continue
        try:
            tables[t] = pd.read_csv(f, dtype=str, keep_default_na=True)
        except pd.errors.EmptyDataError:
            problems.append(f"{t}.csv has no header or rows")
    if problems:
        raise SchemaError(problems)
    off = tables.get("offerings")
    if off is not None:
        starts = off.set_index("offering_id")["start_date"] if "start_date" in off.columns else None
        for t, pairs in DATE_COLUMNS.items():
            df = tables.get(t)
            if df is None:
                continue
            for date_col, day_col in pairs:
                if date_col in df.columns and day_col not in df.columns:
                    if starts is None:
                        problems.append(f"{t}.{date_col} given but offerings.start_date is missing")
                        continue
                    if t in ("enrollments", "assessments", "offerings"):
                        offering = df["offering_id"]
                    else:
                        key = "enrollment_id"
                        enr = tables.get("enrollments")
                        if enr is None:
                            problems.append(f"{t}: cannot convert dates without enrollments.csv")
                            continue
                        offering = df[key].map(enr.set_index("enrollment_id")["offering_id"])
                    df[day_col] = days_from_dates(df[date_col], offering.map(starts), f"{t}.{date_col}", problems)
    if problems:
        raise SchemaError(problems)
    if off is not None and ("exam_start_day" not in off.columns or off["exam_start_day"].isna().all()):
        # no exam dates supplied: the final-exam week from the calendar settings starts the exam period
        off["exam_start_day"] = str(7.0 * (settings.calendar.final_exam_week - 1))
    scale = settings.grading_scale
    has_gpa = "term_records" in tables and len(tables["term_records"]) > 0
    has_att = "activity" in tables and "attendance" in set(tables["activity"].get("channel", pd.Series(dtype=str)))
    targets = {
        "term_gpa": TargetSupport(has_gpa, "true" if has_gpa else "unsupported", "Term GPA from the institutional record.",
                                  "" if has_gpa else "term_records.csv not supplied"),
        "letter": TargetSupport(True, "true", "Final letter grade per course on the configured grading scale."),
        "risk_fw": TargetSupport(True, "true", "Final grade F, or a withdrawal recorded after the checkpoint (up to the configured deadline)."),
        "risk_gpa": TargetSupport(has_gpa, "true" if has_gpa else "unsupported", "Term GPA below the configured threshold.",
                                  "" if has_gpa else "term_records.csv not supplied"),
        "score_proxy": TargetSupport(False, "unsupported", "", "Not used for institutional data (true outcomes exist)."),
    }
    subtypes = sorted(set(tables["activity"].loc[tables["activity"].channel == "lms", "subtype"])) if "activity" in tables else []
    return DatasetBundle(
        dataset_id=dataset_id, dataset_version=version, mode="institutional" if dataset_id == "institutional" else "sample",
        is_synthetic=False, provenance=f"Institutional extract loaded from {directory.name}",
        licence="Institutional data: use only under the recorded approval; never redistribute.",
        tables=tables,
        outcome_scale=OutcomeScale(labels=scale.letters_low_to_high, failing_labels=list(scale.failing_letters), kind="true",
                                   name=scale.name, description="Configured letter-grade scale (lowest first).",
                                   points={b.letter: b.points for b in scale.bands}),
        targets=targets, activity_subtypes=subtypes[:12], has_attendance=has_att,
        withdrawal_deadline_week=settings.calendar.withdrawal_deadline_week,
        score_release_lag_days={"default": settings.calendar.score_release_lag_days},
        calendar_note="Institutional calendar from settings (features stop the day before the final-exam period).",
    )


def export(bundle: DatasetBundle, directory: Path) -> None:
    """Write a bundle in the normalised CSV layout (used to create clearly labelled sample extracts)."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for t in TABLES:
        if t in bundle.tables:
            bundle.tables[t].to_csv(directory / f"{t}.csv", index=False)
