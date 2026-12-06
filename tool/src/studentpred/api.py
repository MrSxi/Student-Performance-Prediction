"""FastAPI application: JSON API + the static dashboard.

Privacy: student identifiers are only ever sent in POST bodies (never in URLs), request bodies are
not logged, and `python -m studentpred serve` disables uvicorn's access log by default.
"""

from __future__ import annotations

import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from . import __version__, alerts, paths, report
from . import batch as batchmod
from . import dashboard as dash
from .adapters import DATASETS
from .config import Settings, load_settings, read_audit_log, save_settings
from .features import TERM_FEATURE_INFO, _base_features
from .reviews import ReviewStore
from .service import PredictionService, latest_artifact

DISCLAIMERS = [
    "Predictions are advisory support signals for trained advisors, not diagnoses or decisions about a student.",
    "Every flag must be reviewed by a human advisor, with context, before any outreach or intervention.",
    "Never use these outputs for admission, grading, discipline or any other consequential decision.",
]


class CohortRequest(BaseModel):
    checkpoint: int
    term_id: str | None = None
    course_id: str | None = None


class SearchRequest(BaseModel):
    query: str = ""
    term_id: str | None = None


class StudentRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    term_id: str | None = None


class StudentReportRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    term_id: str | None = None
    # check-in week shown for each course on the One student page (enrollment_id -> week); missing = latest week
    weeks: dict[str, int] | None = None


class ManualAction(BaseModel):
    id: str | None = Field(default=None, max_length=32)
    title: str = Field(min_length=1, max_length=120)
    detail: str = Field(default="", max_length=600)


class ReviewRequest(BaseModel):
    """An advisor's review of the suggested actions for one course at one check-in week."""
    student_id: str = Field(min_length=1, max_length=64)
    term_id: str = Field(min_length=1, max_length=64)
    enrollment_id: str = Field(min_length=1, max_length=128)
    checkpoint: int
    reviewed_by: str = Field(min_length=2, max_length=80)
    decisions: dict[str, Literal["accepted", "rejected", "pending"]] = Field(default_factory=dict)
    notes: dict[str, str] = Field(default_factory=dict)
    manual: list[ManualAction] = Field(default_factory=list, max_length=10)


class TokenRequest(BaseModel):
    token: str
    explain: bool = False


class SettingsUpdate(BaseModel):
    settings: dict[str, Any]
    reason: str = Field(min_length=3, max_length=500)
    changed_by: str = Field(default="local admin", max_length=80)


class State:
    def __init__(self, settings_path: Path | None, artifact_root: Path | None):
        self.settings_path = settings_path
        self.artifact_root = artifact_root
        self.lock = threading.Lock()
        self.uploads: dict[str, tuple[float, pd.DataFrame]] = {}
        self.results: dict[str, tuple[float, str]] = {}
        self.reload()

    def reload(self) -> None:
        self.settings: Settings = load_settings(self.settings_path)
        art = latest_artifact(self.settings.active_dataset, self.artifact_root)
        self.service: PredictionService | None = PredictionService(art, self.settings) if art else None

    def current(self) -> PredictionService | None:
        """The loaded service; switches to a newer artifact if `train` finished while the server was running."""
        art = latest_artifact(self.settings.active_dataset, self.artifact_root)
        loaded = self.service.dir if self.service is not None else None
        if art is not None and art != loaded:
            with self.lock:
                self.service = PredictionService(art, self.settings)
        elif art is None and loaded is not None and not loaded.exists():
            self.service = None  # artifact folder was removed
        return self.service

    def svc(self) -> PredictionService:
        svc = self.current()
        if svc is None:
            raise HTTPException(409, f"No trained model for the active dataset '{self.settings.active_dataset}'. "
                                     f"Run: python -m studentpred train --dataset {self.settings.active_dataset}")
        return svc

    def reviews(self) -> ReviewStore:
        """Advisor reviews live next to the settings file in tests and second instances, else in data/advisor/."""
        folder = (self.settings_path.parent / "advisor") if self.settings_path is not None else (paths.DATA_DIR / "advisor")
        return ReviewStore(folder, self.settings.active_dataset)

    def prune(self) -> None:
        cutoff = time.time() - 1800
        for store in (self.uploads, self.results):
            for k in [k for k, (t, _) in store.items() if t < cutoff]:
                store.pop(k, None)


def create_app(settings_path: Path | None = None, artifact_root: Path | None = None) -> FastAPI:
    app = FastAPI(title="Student prediction prototype", version=__version__, docs_url="/api/docs", redoc_url=None)
    st = State(settings_path, artifact_root)
    app.state.st = st

    @app.get("/api/status")
    def status() -> dict:
        s = st.settings
        svc = st.current()
        avail = {}
        for d in DATASETS:
            art = latest_artifact(d, st.artifact_root)
            avail[d] = {"description": DATASETS[d], "trained_artifact": art.name if art else None}
        out = {"app_version": __version__, "mode": s.mode, "active_dataset": s.active_dataset, "disclaimers": DISCLAIMERS,
               "predictions_enabled": s.predictions_enabled, "institutional_ready": s.institutional_ready, "datasets": avail,
               "assumptions": {"grading_scale": s.grading_scale.status, "calendar": s.calendar.status,
                               "withdrawal_deadline": {"week": s.calendar.withdrawal_deadline_week, "status": s.calendar.withdrawal_deadline_status,
                                                       "source": s.calendar.withdrawal_deadline_source},
                               "risk_tiers": s.risk.tiers_status, "good_standing": s.academic_standing.status}}
        if svc is None:
            out["model"] = None
            return out
        preds, tp, _ = svc.stored()
        m = svc.manifest
        out["model"] = {"artifact_version": svc.version, "created_at": m["created_at"], "dataset_version": m["dataset_version"],
                        "is_synthetic": m["is_synthetic"], "provenance": m["provenance"], "licence": m["licence"],
                        "gbdt_backend": m["gbdt_backend"], "split": m["split"], "validation_scope": svc.validation_scope(),
                        "targets": svc.target_support(), "disabled_reason": svc.disabled_reason(), "checkpoints": svc.checkpoints,
                        "notes": m.get("notes", []), "counts": {"students": int(preds.student_id.nunique()), "courses": int(preds.course_id.nunique()),
                                                                 "terms": sorted(preds.term_id.unique().tolist()),
                                                                 "enrollment_checkpoint_rows": int(len(preds))}}
        return out

    @app.get("/api/filters")
    def get_filters() -> dict:
        return dash.filters(st.svc())

    @app.post("/api/cohort")
    def post_cohort(req: CohortRequest) -> dict:
        svc = st.svc()
        if req.checkpoint not in svc.checkpoints:
            raise HTTPException(422, f"checkpoint must be one of {svc.checkpoints}")
        return dash.cohort(svc, req.checkpoint, req.term_id, req.course_id)

    @app.post("/api/students/search")
    def post_search(req: SearchRequest) -> dict:
        return {"student_ids": dash.search_students(st.svc(), req.query, req.term_id)}

    @app.post("/api/student")
    def post_student(req: StudentRequest) -> dict:
        res = dash.student_detail(st.svc(), req.student_id, req.term_id)
        if not res.get("found"):
            raise HTTPException(404, "No stored predictions for that pseudonymous ID in the selected term.")
        res["reviews"] = st.reviews().get(res["student_id"], res["term_id"])
        return res

    @app.post("/api/student/review")
    def post_student_review(req: ReviewRequest) -> dict:
        """Save an advisor's accept/reject decisions and added actions. POST only (identifiers stay out of addresses)."""
        svc = st.svc()
        res = dash.student_detail(svc, req.student_id, req.term_id)
        if not res.get("found"):
            raise HTTPException(404, "No stored predictions for that pseudonymous ID in the selected term.")
        course = next((c for c in res["courses"] if str(c["enrollment_id"]) == req.enrollment_id), None)
        week = next((t for t in course["trajectory"] if t["checkpoint"] == req.checkpoint), None) if course else None
        if week is None:
            raise HTTPException(404, "That course and check-in week were not found for this student.")
        known = {a.get("key") for a in (week.get("advice") or {}).get("actions", [])}
        unknown = sorted(set(req.decisions) - known)
        if unknown:
            raise HTTPException(422, f"Unknown action(s) for this check-in: {', '.join(unknown[:5])}")
        try:
            saved = st.reviews().save(req.student_id, res["term_id"], req.enrollment_id, req.checkpoint, req.reviewed_by,
                                      dict(req.decisions), req.notes, [m.model_dump() for m in req.manual])
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return {"saved": True, "review": saved}

    @app.post("/api/student/report")
    def post_student_report(req: StudentReportRequest) -> Response:
        """Plain-language PDF report for one student. POST only, so the identifier never appears in an address."""
        svc = st.svc()
        res = dash.student_detail(svc, req.student_id, req.term_id)
        if not res.get("found"):
            raise HTTPException(404, "No stored predictions for that pseudonymous ID in the selected term.")
        pdf = report.student_report(res, svc, req.weeks, reviews=st.reviews().get(res["student_id"], res["term_id"]))
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", f"student-report-{res['student_id']}-{res['term_id']}").strip("-") + ".pdf"
        return Response(pdf, media_type="application/pdf",
                        headers={"Content-Disposition": f'attachment; filename="{name}"', "Cache-Control": "no-store"})

    @app.get("/api/evaluation")
    def get_evaluation() -> dict:
        svc = st.svc()
        keys = ("dataset_id", "artifact_version", "created_at", "split", "targets", "label_definitions", "is_synthetic", "mode",
                "gbdt_backend", "outcome_scale", "notes", "test_term_status", "test_term_note", "score_release_lag_days")
        return {"evaluation": svc.evaluation, "manifest": {k: svc.manifest.get(k) for k in keys},
                "alerts": alerts.evaluation_alerts(svc)}

    @app.get("/api/model-card", response_class=PlainTextResponse)
    def model_card() -> str:
        return (st.svc().dir / "MODEL_CARD.md").read_text(encoding="utf-8")

    @app.get("/api/features")
    def features() -> dict:
        svc = st.current()
        info = {f.name: f for f in _base_features() + TERM_FEATURE_INFO}
        used: dict[str, list[int]] = {}
        if svc:
            for meta in svc.manifest["heads"].values():
                for f in meta["numeric_features"] + meta["categorical_features"]:
                    used.setdefault(f, [])
                    if meta["checkpoint"] not in used[f]:
                        used[f].append(meta["checkpoint"])
        rows = []
        for name in sorted(set(info) | set(used)):
            f = info.get(name)
            rows.append({"name": name, "description": f.description if f else ("LMS actions of this type up to the cut-off" if name.startswith("lms_") else name),
                         "group": f.group if f else ("lms" if name.startswith("lms_") else "context"),
                         "controllable": bool(f.controllable) if f else name.startswith("lms_"),
                         "used_at_checkpoints": sorted(used.get(name, []))})
        return {"features": rows, "excluded": ["final exam scores", "final grades", "activity or submissions after the cut-off",
                                               "withdrawals after the cut-off", "same-term probation/standing", "grade changes",
                                               "protected attributes (audit only)"]}

    @app.get("/api/settings")
    def get_settings() -> dict:
        return {"settings": st.settings.model_dump(), "audit": read_audit_log(None if st.settings_path is None else st.settings_path.parent / "audit_log.jsonl", 50)}

    @app.put("/api/settings")
    def put_settings(req: SettingsUpdate) -> Any:
        try:
            new = Settings.model_validate(req.settings)
        except ValidationError as e:
            return JSONResponse(status_code=422, content={"errors": [f"{'.'.join(str(x) for x in err['loc'])}: {err['msg']}" for err in e.errors()]})
        with st.lock:
            audit_path = None if st.settings_path is None else st.settings_path.parent / "audit_log.jsonl"
            changes = save_settings(new, req.reason, req.changed_by, st.settings_path, audit_path)
            st.reload()
        return {"saved": True, "changes": changes}

    @app.get("/api/batch/template", response_class=PlainTextResponse)
    def batch_template() -> Response:
        return Response(batchmod.template_csv(st.svc()), media_type="text/csv",
                        headers={"Content-Disposition": "attachment; filename=snapshot_template.csv"})

    @app.post("/api/batch/validate")
    async def batch_validate(file: UploadFile = File(...)) -> dict:
        svc = st.svc()
        raw = await file.read()
        rep, df = batchmod.parse_and_validate(raw, svc)
        token = None
        if rep.ok and df is not None:
            st.prune()
            token = secrets.token_urlsafe(16)
            st.uploads[token] = (time.time(), df)
        return {"report": rep.__dict__, "token": token, "note": "The file is held in local memory only for 30 minutes and is never sent elsewhere."}

    @app.post("/api/batch/score")
    def batch_score(req: TokenRequest) -> dict:
        svc = st.svc()
        item = st.uploads.get(req.token)
        if item is None:
            raise HTTPException(404, "Upload expired or unknown; validate the file again.")
        records = batchmod.score(item[1], svc, explain=req.explain)
        flat = batchmod.flatten(records, svc.labels)
        dl = secrets.token_urlsafe(16)
        st.results[dl] = (time.time(), flat.to_csv(index=False))
        summary = {"rows": len(flat), "by_status": flat.risk_status.value_counts().to_dict(),
                   "by_tier": flat.risk_tier.fillna("").value_counts().to_dict()}
        return {"summary": summary, "download_token": dl, "records": records[:200], "truncated": len(records) > 200}

    @app.post("/api/batch/download")
    def batch_download(req: TokenRequest) -> Response:
        item = st.results.get(req.token)
        if item is None:
            raise HTTPException(404, "Result expired; score the file again.")
        return Response(item[1], media_type="text/csv", headers={"Content-Disposition": "attachment; filename=predictions.csv"})

    @app.post("/api/predict")
    def predict(rows: list[dict[str, Any]]) -> dict:
        svc = st.svc()
        df = pd.DataFrame(rows)
        rep, clean = batchmod.parse_and_validate(df.to_csv(index=False).encode(), svc)
        if not rep.ok:
            raise HTTPException(422, {"errors": rep.errors})
        return {"predictions": batchmod.score(clean, svc, explain=True), "warnings": rep.warnings}

    ui = paths.UI_DIR
    if ui.exists():
        app.mount("/", NoCacheStatic(directory=ui, html=True), name="ui")
    return app


class NoCacheStatic(StaticFiles):
    """Dashboard files are revalidated on every load (ETag), so an updated UI is never served from a stale cache."""

    def file_response(self, *args, **kwargs):
        resp = super().file_response(*args, **kwargs)
        resp.headers["Cache-Control"] = "no-cache"
        return resp
