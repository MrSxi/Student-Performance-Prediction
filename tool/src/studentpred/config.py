"""Validated, file-based configuration with an append-only audit log.

Administrators change the academic calendar, grading scale, risk definition, thresholds and
advisor capacity here (or in the dashboard Settings page) without touching source code.
Several defaults are LEGACY or PROVISIONAL assumptions; each carries a `status` field so the
UI can label them.
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from . import paths

AssumptionStatus = Literal["confirmed", "legacy_unconfirmed", "provisional", "user_reported_unconfirmed"]


class GradeBand(BaseModel):
    letter: str = Field(min_length=1, max_length=4)
    min_pct: float = Field(ge=0, le=100)
    max_pct: float = Field(ge=0, le=100)
    points: float = Field(ge=0, le=5)


class GradingScale(BaseModel):
    """Bands are listed best grade first. Ordinal index 0 = lowest grade (F)."""

    name: str = "AURAK example scale"
    source: str = "AURAK Undergraduate Syllabus Example, Fall 2018 (W17)"
    status: AssumptionStatus = "legacy_unconfirmed"
    failing_letters: list[str] = Field(default_factory=lambda: ["F"])
    bands: list[GradeBand]

    @model_validator(mode="after")
    def _check(self) -> GradingScale:
        letters = [b.letter for b in self.bands]
        if len(set(letters)) != len(letters):
            raise ValueError("grading scale letters must be unique")
        if len(self.bands) < 2:
            raise ValueError("grading scale needs at least two grades")
        prev_min = None
        prev_points = None
        for b in self.bands:
            if b.min_pct > b.max_pct:
                raise ValueError(f"band {b.letter}: min_pct > max_pct")
            if prev_min is not None and b.max_pct >= prev_min:
                raise ValueError(f"band {b.letter} overlaps the band above it; list bands best first, non-overlapping")
            if prev_points is not None and b.points > prev_points:
                raise ValueError(f"band {b.letter}: grade points must not increase down the scale")
            prev_min, prev_points = b.min_pct, b.points
        if self.bands[-1].min_pct != 0:
            raise ValueError("lowest band must start at 0%")
        if self.bands[0].max_pct != 100:
            raise ValueError("highest band must end at 100%")
        for f in self.failing_letters:
            if f not in letters:
                raise ValueError(f"failing letter {f} is not on the scale")
        return self

    @property
    def letters_low_to_high(self) -> list[str]:
        return [b.letter for b in reversed(self.bands)]

    def points_for(self, letter: str) -> float:
        for b in self.bands:
            if b.letter == letter:
                return b.points
        raise KeyError(letter)

    def letter_for_pct(self, pct: float) -> str:
        # Marks are compared after rounding to 0.01 to avoid gaps such as 94.5 between 90-94 and 95-100.
        p = round(float(pct), 2)
        for b in self.bands:
            if p >= b.min_pct:
                return b.letter
        return self.bands[-1].letter


class Calendar(BaseModel):
    teaching_weeks: int = Field(15, ge=1, le=30)
    final_exam_week: int = Field(16, ge=1, le=32)
    checkpoints: list[int] = Field(default_factory=lambda: [0, 4, 8, 12, 16])
    withdrawal_deadline_week: int | None = Field(8, description="Last teaching week in which a withdrawal (W) can be recorded; None = no deadline")
    withdrawal_deadline_status: AssumptionStatus = "user_reported_unconfirmed"
    withdrawal_deadline_source: str = "User note, 8 Oct 2026: AURAK withdrawal period ends right after week 8 ends. Confirm with the Registrar."
    week0_include_preterm_activity: bool = False
    score_release_lag_days: float = Field(7.0, ge=0, le=60, description="Days between submission and the score being visible to advisors, "
                                                                          "used when a release date is not recorded")
    score_release_lag_status: AssumptionStatus = "provisional"
    status: AssumptionStatus = "legacy_unconfirmed"
    source: str = "AURAK example syllabus, Fall 2018: 15 teaching weeks, final exam in week 16 (W17)"

    @field_validator("checkpoints")
    @classmethod
    def _sorted_unique(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("at least one checkpoint is required")
        if any(c < 0 for c in v):
            raise ValueError("checkpoints must be >= 0")
        if sorted(set(v)) != v:
            raise ValueError("checkpoints must be strictly increasing")
        return v

    @model_validator(mode="after")
    def _check(self) -> Calendar:
        if self.final_exam_week <= self.teaching_weeks - 1:
            raise ValueError("final_exam_week must come after the teaching weeks")
        if max(self.checkpoints) > self.final_exam_week:
            raise ValueError("checkpoints cannot be later than the final-exam week")
        if self.withdrawal_deadline_week is not None and not (0 <= self.withdrawal_deadline_week <= self.final_exam_week):
            raise ValueError("withdrawal_deadline_week must be between 0 and final_exam_week")
        return self


class AcademicStanding(BaseModel):
    good_standing_min_cgpa: float = Field(2.0, ge=0, le=5)
    status: AssumptionStatus = "legacy_unconfirmed"
    source: str = "AURAK Student Handbook 2016-17, p.50 (W18)"


class RiskConfig(BaseModel):
    primary_event: Literal["fail_or_withdraw"] = "fail_or_withdraw"
    secondary_event_enabled: bool = True
    gpa_threshold: float = Field(2.0, ge=0, le=5, description="Secondary event: term GPA below this value")
    advisor_capacity_mode: Literal["fraction", "count"] = "fraction"
    advisor_capacity_fraction: float = Field(0.10, gt=0, le=1)
    advisor_capacity_count: int = Field(50, ge=1)
    elevated_threshold: float = Field(0.25, gt=0, lt=1)
    elevated_relative_multiplier: float = Field(
        2.0, ge=0, le=20,
        description="For rare outcomes: Elevated also starts at this multiple of the usual rate (the event rate in the training terms "
                    "at that checkpoint) when that is lower than elevated_threshold. Without it, an outcome as rare as SED's 1% fail "
                    "rate never reaches a 25% cut-off and nobody is flagged. 0 switches it off.")
    tiers_status: AssumptionStatus = "provisional"
    tiers_note: str = "Advisor capacity is unknown; these thresholds are placeholders to be set by the advising team."

    def capacity_for(self, cohort_size: int) -> int:
        if cohort_size <= 0:
            return 0
        if self.advisor_capacity_mode == "count":
            return min(self.advisor_capacity_count, cohort_size)
        return max(1, int(round(self.advisor_capacity_fraction * cohort_size)))

    def elevated_cutoff(self, usual_rate: float | None) -> float:
        """The probability from which a student is Elevated: elevated_threshold, or elevated_relative_multiplier x the usual
        rate if that is lower (rare outcomes). Common outcomes keep elevated_threshold unchanged."""
        thr = self.elevated_threshold
        if usual_rate is None or self.elevated_relative_multiplier <= 0 or not (0 < usual_rate < 1):
            return thr
        return float(min(thr, self.elevated_relative_multiplier * usual_rate))


class FairnessConfig(BaseModel):
    audit_attributes: list[str] = Field(default_factory=lambda: ["gender", "age_band", "disability", "imd_band", "nationality_group"])
    min_group_size: int = Field(50, ge=5)
    min_group_events: int = Field(10, ge=1)


class PrivacyConfig(BaseModel):
    retention_days_guidance: int = Field(365, ge=1)
    log_student_ids: bool = False
    retention_note: str = (
        "Guidance only: delete derived snapshots and prediction exports after the retention period. "
        "The application never deletes user files automatically."
    )


class ModelConfig(BaseModel):
    gbdt_backend: Literal["auto", "lightgbm", "sklearn_hgb"] = "auto"
    seed: int = 42
    interval_coverage: float = Field(0.80, gt=0.5, lt=0.99)
    bootstrap_resamples: int = Field(200, ge=0, le=2000)
    calibration_method: Literal["auto", "sigmoid", "isotonic"] = "auto"
    letter_min_class_count: int = Field(15, ge=1, description="Below this many training examples a grade triggers the 5-band fallback")
    tuning: Literal["none", "light"] = "light"
    monotone_constraints: bool = Field(True, description="C1 trees may not let risk rise as coursework, attendance or prior grades rise "
                                                         "(or fall as missing work rises), holding other inputs fixed")
    test_term_status: Literal["development", "confirmatory"] = Field(
        "development", description="'development' = the test term has been looked at while the method was being built, so its metrics "
                                   "are optimistic; 'confirmatory' only for a frozen method scored once on a term nobody inspected")


class InstitutionalAuthorization(BaseModel):
    authorized: bool = False
    approval_reference: str = ""
    approved_by: str = ""
    note: str = "Institutional (AURAK) data may be used only after ethics review and data-use approval are recorded here."


class Settings(BaseModel):
    mode: Literal["sample", "public", "institutional"] = "sample"
    active_dataset: str = "synthetic"
    predictions_enabled: bool = True
    institutional: InstitutionalAuthorization = Field(default_factory=InstitutionalAuthorization)
    calendar: Calendar = Field(default_factory=Calendar)
    grading_scale: GradingScale
    academic_standing: AcademicStanding = Field(default_factory=AcademicStanding)
    risk: RiskConfig = Field(default_factory=RiskConfig)
    fairness: FairnessConfig = Field(default_factory=FairnessConfig)
    privacy: PrivacyConfig = Field(default_factory=PrivacyConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)

    @model_validator(mode="after")
    def _check_mode(self) -> Settings:
        expected = {"synthetic": "sample", "oulad": "public", "kuleuven": "public", "sed": "public", "institutional": "institutional"}
        want = expected.get(self.active_dataset)
        if want is None:
            raise ValueError(f"unknown active_dataset '{self.active_dataset}'")
        if want != self.mode:
            raise ValueError(f"active_dataset '{self.active_dataset}' requires mode '{want}', not '{self.mode}'")
        return self

    @property
    def institutional_ready(self) -> bool:
        a = self.institutional
        return bool(a.authorized and a.approval_reference.strip() and a.approved_by.strip())


def default_grading_scale() -> GradingScale:
    rows = [("A", 95, 100, 4.0), ("A-", 90, 94.99, 3.7), ("B+", 86, 89.99, 3.3), ("B", 83, 85.99, 3.0),
            ("B-", 80, 82.99, 2.7), ("C+", 76, 79.99, 2.3), ("C", 73, 75.99, 2.0), ("C-", 70, 72.99, 1.7),
            ("D+", 66, 69.99, 1.3), ("D", 60, 65.99, 1.0), ("F", 0, 59.99, 0.0)]
    return GradingScale(bands=[GradeBand(letter=a, min_pct=b, max_pct=c, points=d) for a, b, c, d in rows])


def default_settings() -> Settings:
    return Settings(grading_scale=default_grading_scale())


def write_example(path: Path | None = None) -> Path:
    path = path or paths.SETTINGS_EXAMPLE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(default_settings().model_dump_json(indent=2), encoding="utf-8")
    return path


def load_settings(path: Path | None = None) -> Settings:
    path = path or paths.SETTINGS_FILE
    if not path.exists():
        if not paths.SETTINGS_EXAMPLE_FILE.exists():
            write_example()
        path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(paths.SETTINGS_EXAMPLE_FILE, path)
    return Settings.model_validate_json(path.read_text(encoding="utf-8"))


def _diff(old: Any, new: Any, prefix: str = "") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in sorted(set(old) | set(new)):
            out += _diff(old.get(k), new.get(k), f"{prefix}.{k}" if prefix else k)
    elif old != new:
        out.append({"path": prefix, "old": old, "new": new})
    return out


def save_settings(new: Settings, reason: str, changed_by: str = "local admin", path: Path | None = None,
                  audit_path: Path | None = None) -> list[dict[str, Any]]:
    """Validate (already done by pydantic), write the file and append an audit entry. Returns the diff."""
    path = path or paths.SETTINGS_FILE
    audit_path = audit_path or paths.AUDIT_LOG_FILE
    # diff against the file as stored, so added or removed keys (schema changes) are logged too
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else default_settings().model_dump()
    changes = _diff(old, json.loads(new.model_dump_json()))
    if not reason.strip():
        raise ValueError("a reason is required for every configuration change")
    path.write_text(new.model_dump_json(indent=2), encoding="utf-8")
    entry = {"timestamp": datetime.now(UTC).isoformat(timespec="seconds"), "changed_by": changed_by,
             "reason": reason.strip(), "changes": changes}
    with open(audit_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")
    return changes


def read_audit_log(audit_path: Path | None = None, limit: int = 100) -> list[dict[str, Any]]:
    audit_path = audit_path or paths.AUDIT_LOG_FILE
    if not audit_path.exists():
        return []
    lines = audit_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(x) for x in lines[-limit:]][::-1]
