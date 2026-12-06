"""Batch CSV validation and scoring. Inputs are checkpoint *snapshot* rows (one per enrollment per
checkpoint) for the same dataset as the loaded model. Validation messages refer to row numbers and
column names only; they never echo student identifiers or values."""

from __future__ import annotations

import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import _base_features, has_individual_history
from .service import PredictionService

KEY_REQUIRED = ["dataset_id", "checkpoint", "enrollment_id", "student_id", "course_id", "term_id"]
CONTEXT_KEYS = ("term_order", "insufficient_history", "n_withdrawn_to_date")
MAX_BYTES = 25 * 1024 * 1024


@dataclass
class ValidationReport:
    ok: bool
    n_rows: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    columns: list[dict] = field(default_factory=list)
    checkpoints: list[int] = field(default_factory=list)
    preview: list[dict] = field(default_factory=list)


def expected_feature_columns(svc: PredictionService) -> list[str]:
    cols: list[str] = []
    for meta in svc.manifest["heads"].values():
        if meta["target"] in ("term_gpa", "risk_gpa"):
            continue
        for c in meta["numeric_features"] + meta["categorical_features"]:
            if c not in cols:
                cols.append(c)
    return cols


def _categorical_columns(svc: PredictionService) -> set[str]:
    return {"course_id"} | {c for m in svc.manifest["heads"].values() for c in m["categorical_features"]}


def _has_gpa_head(svc: PredictionService) -> bool:
    return any(m["target"] == "term_gpa" for m in svc.manifest["heads"].values())


def _context_columns(svc: PredictionService) -> list[str]:
    """Registration-context features declared by the dataset (they count as individual history at week 0)."""
    base = {f.name for f in _base_features()}
    return [c for c in expected_feature_columns(svc) if c not in base and not c.startswith("lms_") and c not in _categorical_columns(svc)]


def template_csv(svc: PredictionService) -> str:
    extra = ["n_withdrawn_to_date"] if _has_gpa_head(svc) else []
    cols = KEY_REQUIRED + ["term_order", "insufficient_history", "credits"] + extra + \
        [c for c in expected_feature_columns(svc) if c not in KEY_REQUIRED + ["credits"]]
    return ",".join(dict.fromkeys(cols)) + "\n"


def parse_and_validate(raw: bytes, svc: PredictionService) -> tuple[ValidationReport, pd.DataFrame | None]:
    rep = ValidationReport(ok=False)
    if not raw or not raw.strip():
        rep.errors.append("The file is empty.")
        return rep, None
    if len(raw) > MAX_BYTES:
        rep.errors.append(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB; split it into smaller batches.")
        return rep, None
    try:
        df = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=True)
    except Exception:
        rep.errors.append("The file could not be read as CSV (check the delimiter and encoding: UTF-8, comma-separated).")
        return rep, None
    rep.n_rows = len(df)
    if not len(df):
        rep.errors.append("The file has a header but no rows.")
        return rep, None
    missing_keys = [c for c in KEY_REQUIRED if c not in df.columns]
    if missing_keys:
        rep.errors.append("Missing required column(s): " + ", ".join(missing_keys))
    feats = expected_feature_columns(svc)
    for c in df.columns:
        if c in KEY_REQUIRED or c in CONTEXT_KEYS:
            status = "key"
        elif c.startswith("y_"):
            status = "label_ignored"
        elif c in feats:
            status = "feature"
        else:
            status = "ignored"
        rep.columns.append({"column": c, "status": status})
    pct_from = {"lms_total_pct": "lms_total", "lms_last2w_pct": "lms_last2w"}
    for c in feats:
        if c not in df.columns and not (c in pct_from and pct_from[c] in df.columns):
            rep.columns.append({"column": c, "status": "missing_feature"})
    n_missing_feats = sum(1 for c in rep.columns if c["status"] == "missing_feature")
    if n_missing_feats:
        rep.warnings.append(f"{n_missing_feats} model feature column(s) are missing and will be treated as unknown.")
    if any(c["status"] == "label_ignored" for c in rep.columns):
        rep.warnings.append("Outcome/label columns (y_*) were found and will be ignored; they are never model inputs.")
    if missing_keys:
        return rep, None
    ds = sorted(df.dataset_id.dropna().unique().tolist())
    if ds != [svc.dataset_id]:
        rep.errors.append(f"dataset_id must be '{svc.dataset_id}' for the loaded model; found {ds[:3]}. "
                          "Datasets are never mixed: score each dataset with its own model.")
    ck = pd.to_numeric(df.checkpoint, errors="coerce")
    bad_ck = ck.isna() | ~ck.isin(svc.checkpoints)
    if bad_ck.any():
        rows = (np.where(bad_ck)[0][:5] + 2).tolist()
        rep.errors.append(f"checkpoint must be one of {svc.checkpoints}; invalid on {int(bad_ck.sum())} row(s), e.g. file rows {rows}.")
    else:
        rep.checkpoints = sorted(ck.astype(int).unique().tolist())
    for c in ("enrollment_id", "student_id"):
        empty = df[c].isna() | (df[c].astype(str).str.strip() == "")
        if empty.any():
            rep.errors.append(f"{c} is empty on {int(empty.sum())} row(s).")
    dup = df.duplicated(["enrollment_id", "checkpoint"])
    if dup.any():
        rep.errors.append(f"{int(dup.sum())} duplicate enrollment_id + checkpoint row(s).")
    cats = _categorical_columns(svc)
    for c in feats:
        if c in df.columns and c not in cats:
            v = pd.to_numeric(df[c], errors="coerce")
            bad = v.isna() & df[c].notna() & (df[c].astype(str).str.strip() != "")
            if bad.any():
                rep.errors.append(f"Column '{c}' has {int(bad.sum())} non-numeric value(s).")
    if _has_gpa_head(svc) and "n_withdrawn_to_date" not in df.columns:
        rep.warnings.append("No 'n_withdrawn_to_date' column: courses already withdrawn this term are assumed to be 0 for the "
                            "term-GPA estimate. Add the column (per student and term) if any student has withdrawn.")
    rep.preview = df.head(5).drop(columns=[c for c in df.columns if c.startswith("y_")]).fillna("").to_dict(orient="records")
    rep.ok = not rep.errors
    if not rep.ok:
        return rep, None
    for c in feats:
        if c in df.columns and c not in cats:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df["checkpoint"] = df.checkpoint.astype(int)
    # Week-0 rows without any individual information get a course baseline. The flag is recomputed from the row's own
    # inputs, so a file cannot turn a baseline into an "individual" prediction by leaving the column out or setting it false.
    computed = (df.checkpoint == 0) & ~has_individual_history(df, _context_columns(svc))
    given = df.insufficient_history.astype(str).str.lower().isin(["true", "1", "yes"]) if "insufficient_history" in df.columns \
        else pd.Series(False, index=df.index)
    overridden = int((computed & ~given).sum())
    if overridden:
        rep.warnings.append(f"{overridden} week-0 row(s) have no prior record, admission score or registration context; they are "
                            "scored as course baselines whatever the 'insufficient_history' column says.")
    df["insufficient_history"] = computed | given
    # LMS percentiles are relative to classmates; if the upload has counts but no percentiles, rank within the upload
    missing_pct = [c for c, src in pct_from.items() if c in feats and c not in df.columns and src in df.columns]
    if missing_pct:
        grp = df.groupby(["course_id", "term_id", "checkpoint"])
        for c in missing_pct:
            df[c] = grp[pct_from[c]].rank(pct=True)
        rep.warnings.append("LMS percentile columns were computed within this upload ("
                            + ", ".join(missing_pct) + "); they compare each student only with classmates present in the file.")
    return rep, df.drop(columns=[c for c in df.columns if c.startswith("y_")])


def score(df: pd.DataFrame, svc: PredictionService, explain: bool = False) -> list[dict]:
    out: list[dict] = []
    for k, g in df.groupby("checkpoint"):
        out += svc.predict(g, int(k), explain=explain)
    return out


def flatten(records: list[dict], labels: list[str]) -> pd.DataFrame:
    rows = []
    for r in records:
        o = r["outputs"]
        row = {"enrollment_id": r["enrollment_id"], "student_id": r["student_id"], "course_id": r["course_id"], "term_id": r["term_id"],
               "checkpoint": r["checkpoint"], "dataset_id": r["dataset_id"], "is_synthetic": r["is_synthetic"],
               "model_version": r["model_version"], "predicted_at": r["predicted_at"],
               "risk_status": o["risk_fw"].get("status"), "risk_probability": o["risk_fw"].get("probability"),
               "risk_course_baseline": o["risk_fw"].get("course_baseline_probability"), "risk_tier": o["risk_fw"].get("tier"),
               "risk_tier_status": o["risk_fw"].get("tier_status"), "risk_event": o["risk_fw"].get("event_definition"),
               "grade_status": o["letter"].get("status"), "grade_kind": o["letter"].get("kind"), "grade_most_likely": o["letter"].get("most_likely"),
               "grade_predicted": o["letter"].get("predicted_grade"), "grade_rule": o["letter"].get("grade_rule")}
        for lab in labels:
            row[f"p_grade_{lab}"] = (o["letter"].get("probabilities") or {}).get(lab)
        row.update({"score_proxy_status": o["score_proxy"].get("status"), "score_proxy": o["score_proxy"].get("value"),
                    "score_proxy_lo": (o["score_proxy"].get("interval") or [None, None])[0],
                    "score_proxy_hi": (o["score_proxy"].get("interval") or [None, None])[1],
                    "term_gpa_status": o["term_gpa"].get("status"), "term_gpa": o["term_gpa"].get("value"),
                    "term_gpa_lo": (o["term_gpa"].get("interval") or [None, None])[0],
                    "term_gpa_hi": (o["term_gpa"].get("interval") or [None, None])[1],
                    "gpa_risk_status": o["risk_gpa"].get("status"), "gpa_risk_probability": o["risk_gpa"].get("probability"),
                    "warnings": " | ".join(r["warnings"]), "notice": r["advisory_notice"]})
        rows.append(row)
    return pd.DataFrame(rows)
