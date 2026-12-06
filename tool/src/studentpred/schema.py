"""Normalised internal schema shared by every dataset adapter, plus validation.

Tables (one pandas DataFrame each):

students            student_id*, admission_score (0-100, optional), entry_term_id (optional)
terms               term_id*, term_order (int, increasing in time), label
offerings           offering_id*, course_id, term_id, credits (optional), length_days, start_date (optional ISO date),
                    exam_start_day (optional: first day of the final-exam period; feature cut-offs stop the day before)
enrollments         enrollment_id*, student_id, offering_id, registration_day, withdrawal_day (NaN = none),
                    outcome_label (grade on the bundle's outcome scale, "W" = withdrawn, "" = unknown),
                    final_mark (0-100, optional) + adapter-declared context columns known at registration
assessments         assessment_id*, offering_id, kind, due_day, weight (% of coursework), is_final_exam
assessment_results  enrollment_id, assessment_id, submitted_day, score (0-100), is_banked (optional),
                    released_day (optional: day the score became visible; default submitted_day + the bundle's release lag)
activity            enrollment_id, day, channel ("lms" | "attendance"), subtype, value
term_records        student_id, term_id, term_gpa (NaN if unknown), credits   [true GPA sources only]
audit_attributes    student_id + protected attributes (AUDIT ONLY - never model inputs)

Keys marked * must be unique. All "day" columns are integer offsets from the offering's first
teaching day (see timeline.py). IDs are pseudonymous strings.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from . import SCHEMA_VERSION

TABLE_SPEC: dict[str, dict[str, str]] = {
    "students": {"student_id": "str"},
    "terms": {"term_id": "str", "term_order": "int"},
    "offerings": {"offering_id": "str", "course_id": "str", "term_id": "str", "length_days": "float"},
    "enrollments": {"enrollment_id": "str", "student_id": "str", "offering_id": "str", "registration_day": "float",
                    "withdrawal_day": "float", "outcome_label": "str"},
    "assessments": {"assessment_id": "str", "offering_id": "str", "kind": "str", "due_day": "float", "weight": "float",
                    "is_final_exam": "bool"},
    "assessment_results": {"enrollment_id": "str", "assessment_id": "str", "submitted_day": "float", "score": "float"},
    "activity": {"enrollment_id": "str", "day": "float", "channel": "str", "subtype": "str", "value": "float"},
    "term_records": {"student_id": "str", "term_id": "str", "term_gpa": "float", "credits": "float"},
    "audit_attributes": {"student_id": "str"},
}
OPTIONAL_COLUMNS: dict[str, dict[str, str]] = {
    "students": {"admission_score": "float", "entry_term_id": "str"},
    "offerings": {"credits": "float", "start_date": "str", "exam_start_day": "float"},
    "enrollments": {"final_mark": "float"},
    "assessment_results": {"is_banked": "float", "released_day": "float"},
}
REQUIRED_NONEMPTY = ("students", "terms", "offerings", "enrollments")
UNIQUE_KEYS = {"students": ["student_id"], "terms": ["term_id"], "offerings": ["offering_id"],
               "enrollments": ["enrollment_id"], "assessments": ["assessment_id"],
               "assessment_results": ["enrollment_id", "assessment_id"], "term_records": ["student_id", "term_id"]}

# true = real outcome on the configured (AURAK) scale; external = real outcome on another institution's scale
# (e.g. Universiti Malaya letter grades); proxy = a stand-in outcome; unsupported = not available
TargetKind = Literal["true", "external", "proxy", "unsupported"]


class SchemaError(ValueError):
    """Raised with a list of human-readable problems. Messages never contain student identifiers."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("; ".join(problems[:10]) + (f" (+{len(problems) - 10} more)" if len(problems) > 10 else ""))


@dataclass
class TargetSupport:
    supported: bool
    kind: TargetKind
    definition: str
    reason: str = ""


@dataclass
class OutcomeScale:
    """Ordered outcome labels (lowest first) used for the grade/ordinal head of this dataset."""

    labels: list[str]
    failing_labels: list[str]
    kind: TargetKind
    name: str
    description: str
    points: dict[str, float] | None = None  # grade points, only for true letter scales
    absent_fail_labels: list[str] = field(default_factory=list)  # e.g. "X" = no grade at first attempt: counts as fail, not graded

    def index(self, label: str) -> int:
        return self.labels.index(label)

    @property
    def allowed_labels(self) -> set[str]:
        return set(self.labels) | set(self.absent_fail_labels) | {"W", ""}


@dataclass
class FeatureInfo:
    name: str
    description: str
    group: str
    controllable: bool = False


@dataclass
class DatasetBundle:
    dataset_id: str
    dataset_version: str
    mode: Literal["sample", "public", "institutional"]
    is_synthetic: bool
    provenance: str
    licence: str
    tables: dict[str, pd.DataFrame]
    outcome_scale: OutcomeScale
    targets: dict[str, TargetSupport]
    term_split: dict[str, list[str]] | None = None
    # single-term datasets: whole courses are held out instead (train / calibration / test course_ids)
    course_split: dict[str, list[str]] | None = None
    activity_subtypes: list[str] = field(default_factory=list)
    context_features: list[FeatureInfo] = field(default_factory=list)
    categorical_context: list[str] = field(default_factory=list)
    calendar_note: str = ""
    withdrawal_deadline_week: int | None = None  # dataset-specific (OU has no week-8 deadline)
    # days between submission and the score becoming visible, by assessment kind ("default" for the rest);
    # used when assessment_results has no released_day
    score_release_lag_days: dict[str, float] = field(default_factory=dict)
    has_attendance: bool = False
    schema_version: str = SCHEMA_VERSION
    notes: list[str] = field(default_factory=list)

    def table(self, name: str) -> pd.DataFrame:
        if name in self.tables:
            return self.tables[name]
        cols = list(TABLE_SPEC.get(name, {})) + list(OPTIONAL_COLUMNS.get(name, {}))
        return pd.DataFrame(columns=cols)


def _coerce(df: pd.DataFrame, table: str, problems: list[str]) -> pd.DataFrame:
    df = df.copy()
    spec = {**TABLE_SPEC.get(table, {}), **{c: t for c, t in OPTIONAL_COLUMNS.get(table, {}).items() if c in df.columns}}
    for col, kind in spec.items():
        if col not in df.columns:
            continue
        if kind == "str":
            df[col] = df[col].astype("string").fillna("").astype(str) if col == "outcome_label" else df[col].astype(str)
        elif kind in ("float", "int"):
            num = pd.to_numeric(df[col], errors="coerce")
            bad = int((num.isna() & df[col].notna() & (df[col].astype(str).str.strip() != "")).sum())
            if bad:
                problems.append(f"{table}.{col}: {bad} value(s) are not numeric")
            df[col] = num
            if kind == "int" and num.notna().all():
                df[col] = num.astype(int)
        elif kind == "bool":
            df[col] = df[col].map(lambda v: str(v).strip().lower() in ("1", "true", "yes", "t", "y"))
    return df


def validate_bundle(bundle: DatasetBundle, grading_letters_low_to_high: list[str] | None = None) -> DatasetBundle:
    """Check columns, types, keys, ranges, labels and grade scale. Returns a bundle with coerced dtypes."""
    problems: list[str] = []
    tables: dict[str, pd.DataFrame] = {}
    for name, spec in TABLE_SPEC.items():
        if name not in bundle.tables:
            if name in REQUIRED_NONEMPTY:
                problems.append(f"missing table '{name}'")
            continue
        df = bundle.tables[name]
        if name in REQUIRED_NONEMPTY and len(df) == 0:
            problems.append(f"table '{name}' is empty")
        missing = [c for c in spec if c not in df.columns]
        if missing:
            problems.append(f"table '{name}' is missing column(s): {', '.join(missing)}")
            continue
        tables[name] = _coerce(df, name, problems)
    for name, keys in UNIQUE_KEYS.items():
        df = tables.get(name)
        if df is not None and len(df) and all(k in df.columns for k in keys):
            dup = int(df.duplicated(keys).sum())
            if dup:
                problems.append(f"table '{name}': {dup} duplicate key(s) on {'+'.join(keys)}")
    # foreign keys
    def fk(child: str, col: str, parent: str, pcol: str) -> None:
        c, p = tables.get(child), tables.get(parent)
        if c is None or p is None or not len(c):
            return
        missing = int((~c[col].isin(set(p[pcol]))).sum())
        if missing:
            problems.append(f"{child}.{col}: {missing} value(s) have no matching {parent}.{pcol}")
    fk("offerings", "term_id", "terms", "term_id")
    fk("enrollments", "student_id", "students", "student_id")
    fk("enrollments", "offering_id", "offerings", "offering_id")
    fk("assessments", "offering_id", "offerings", "offering_id")
    fk("assessment_results", "enrollment_id", "enrollments", "enrollment_id")
    fk("assessment_results", "assessment_id", "assessments", "assessment_id")
    fk("activity", "enrollment_id", "enrollments", "enrollment_id")
    fk("term_records", "term_id", "terms", "term_id")
    # ranges
    ar = tables.get("assessment_results")
    if ar is not None and len(ar):
        out = int(((ar["score"] < 0) | (ar["score"] > 100)).sum())
        if out:
            problems.append(f"assessment_results.score: {out} value(s) outside 0-100")
        if "released_day" in ar.columns:
            early = int((ar["released_day"] < ar["submitted_day"]).sum())
            if early:
                problems.append(f"assessment_results.released_day: {early} score(s) released before they were submitted")
    a = tables.get("assessments")
    if a is not None and len(a) and int((a["weight"] < 0).sum()):
        problems.append("assessments.weight: negative weights")
    act = tables.get("activity")
    if act is not None and len(act):
        bad_ch = sorted(set(act["channel"]) - {"lms", "attendance"})
        if bad_ch:
            problems.append(f"activity.channel: unexpected value(s) {bad_ch}")
    en = tables.get("enrollments")
    if en is not None and len(en):
        allowed = bundle.outcome_scale.allowed_labels
        unexpected = sorted(set(en["outcome_label"]) - allowed)
        if unexpected:
            problems.append(f"enrollments.outcome_label: unexpected label(s) {unexpected[:8]} (allowed: {sorted(allowed)})")
        if "final_mark" in en.columns:
            out = int(((en["final_mark"] < 0) | (en["final_mark"] > 100)).sum())
            if out:
                problems.append(f"enrollments.final_mark: {out} value(s) outside 0-100")
        if en["registration_day"].isna().any():
            problems.append("enrollments.registration_day: missing values")
    tr = tables.get("term_records")
    if tr is not None and len(tr):
        bad = int(((tr["term_gpa"] < 0) | (tr["term_gpa"] > 5)).sum())
        if bad:
            problems.append(f"term_records.term_gpa: {bad} value(s) outside 0-5")
    terms = tables.get("terms")
    if terms is not None and len(terms) and terms["term_order"].duplicated().any():
        problems.append("terms.term_order must be unique")
    if bundle.outcome_scale.kind == "true" and grading_letters_low_to_high is not None:
        if bundle.outcome_scale.labels != grading_letters_low_to_high:
            problems.append(
                "grade scale mismatch: dataset letters " + ",".join(bundle.outcome_scale.labels)
                + " do not match the configured grading scale " + ",".join(grading_letters_low_to_high)
                + ". Map the institution's grades explicitly before training.")
    if problems:
        raise SchemaError(problems)
    for name, df in bundle.tables.items():
        if name not in tables:
            tables[name] = df
    bundle.tables = tables
    return bundle


def outcome_flags(enrollments: pd.DataFrame, scale: OutcomeScale) -> pd.DataFrame:
    """Canonical outcome columns: withdrawn (label W), fail (failing grade or absent-fail label), graded,
    ordinal grade index (NaN unless graded). Withdrawal *timing* comes from withdrawal_day."""
    lab = enrollments["outcome_label"].astype(str)
    withdrawn = lab == "W"
    graded = lab.isin(scale.labels)
    idx = lab.map({lbl: i for i, lbl in enumerate(scale.labels)}).where(graded)
    fail = lab.isin(scale.failing_labels) | lab.isin(scale.absent_fail_labels)
    return pd.DataFrame({"withdrawn": withdrawn.values, "fail": fail.values, "graded": graded.values,
                         "grade_index": idx.astype(float).values}, index=enrollments.index)


def days_from_dates(dates: pd.Series, start: pd.Series, label: str, problems: list[str]) -> pd.Series:
    """Convert ISO dates to day offsets from the offering start date; malformed dates are reported."""
    d = pd.to_datetime(dates, errors="coerce", format="mixed")
    s = pd.to_datetime(start, errors="coerce", format="mixed")
    bad = int((d.isna() & dates.notna() & (dates.astype(str).str.strip() != "")).sum())
    if bad:
        problems.append(f"{label}: {bad} malformed date(s)")
    return (d.dt.normalize() - s.dt.normalize()).dt.days.astype(float)


def empty_like(name: str) -> pd.DataFrame:
    cols = list(TABLE_SPEC[name]) + list(OPTIONAL_COLUMNS.get(name, {}))
    return pd.DataFrame({c: pd.Series(dtype=object) for c in cols})


def nan_if_none(x: float | None) -> float:
    return np.nan if x is None else float(x)
