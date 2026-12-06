"""Prediction service: loads a versioned artifact and turns validated checkpoint snapshots into
predictions with explicit status, definitions, uncertainty, tiers, explanations and warnings.

Statuses per output: "ok" | "unsupported" (dataset cannot support the target) | "disabled" (config) |
"insufficient_history" (week 0 with no individual information: a course baseline is returned instead,
clearly labelled) | "no_signal" (no model showed skill on the calibration term at this checkpoint: the
baseline is returned instead, clearly labelled) | "no_model" (target supported but no model at this checkpoint).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from . import paths
from .config import Settings
from .features import TERM_FEATURE_INFO, TERM_MEAN_COLS, _base_features
from .metrics import summarise_grades
from .timeline import withdrawal_open_after

TIER_HIGH, TIER_ELEVATED, TIER_LOWER = "High - priority review", "Elevated", "Lower"
GROUP_LABELS = {"coursework": ("Coursework so far (scores, missing or late work)", True), "attendance": ("Attendance", True),
                "lms": ("LMS / online activity", True), "prior": ("Prior academic record", False),
                "course": ("Course history and difficulty", False), "context": ("Enrollment context (load, timing)", False),
                "other": ("Other factors", False)}


def group_factors(factors: list[dict], top: int = 5) -> list[dict]:
    """Sum per-feature contributions within plain-language groups. Correlated features (e.g. two coursework
    averages) often carry opposite signs individually; their group total is the meaningful signal."""
    groups: dict[str, dict] = {}
    for f in factors:
        g = f.get("group", "other")
        d = groups.setdefault(g, {"contribution": 0.0, "features": []})
        d["contribution"] += f["contribution"]
        d["features"].append(f)
    out = []
    for g, d in groups.items():
        label, ctrl = GROUP_LABELS.get(g, GROUP_LABELS["other"])
        members = sorted(d["features"], key=lambda x: -abs(x["contribution"]))[:3]
        out.append({"group": g, "label": label, "controllable": ctrl, "contribution": d["contribution"],
                    "direction": "raises risk" if d["contribution"] > 0 else "lowers risk",
                    "method": d["features"][0]["method"], "main_features": [m["feature"] for m in members]})
    out.sort(key=lambda x: -abs(x["contribution"]))
    return [o for o in out if abs(o["contribution"]) > 1e-9][:top]


def latest_artifact(dataset_id: str, root: Path | None = None) -> Path | None:
    base = (root or paths.ARTIFACT_DIR) / dataset_id
    latest = base / "LATEST"
    if latest.exists():
        p = base / latest.read_text(encoding="utf-8").strip()
        if (p / "manifest.json").exists():
            return p
    cands = sorted([p for p in base.glob(f"{dataset_id}-*") if (p / "manifest.json").exists()]) if base.exists() else []
    return cands[-1] if cands else None


def assign_tiers(p: np.ndarray, settings: Settings, usual_rate: float | None = None) -> tuple[np.ndarray, int]:
    """Tiers within one cohort. 'High' = top-N by probability where N = advisor capacity, and only if the
    probability reaches the elevated cut-off. The cut-off is the elevated threshold, or a multiple of the usual rate when
    the outcome is rare (RiskConfig.elevated_cutoff). Thresholds are PROVISIONAL configuration values."""
    p = np.asarray(p, float)
    n = int(np.isfinite(p).sum())
    cap = settings.risk.capacity_for(n)
    thr = settings.risk.elevated_cutoff(usual_rate)
    order = np.argsort(-np.nan_to_num(p, nan=-1), kind="stable")
    rank = np.empty(len(p), int)
    rank[order] = np.arange(len(p))
    tiers = np.where((rank < cap) & (p >= thr), TIER_HIGH, np.where(p >= thr, TIER_ELEVATED, TIER_LOWER))
    tiers = np.where(np.isfinite(p), tiers, "")
    return tiers, cap


class PredictionService:
    def __init__(self, artifact: Path, settings: Settings):
        self.dir = Path(artifact)
        self.settings = settings
        self.manifest = json.loads((self.dir / "manifest.json").read_text(encoding="utf-8"))
        self.evaluation = json.loads((self.dir / "evaluation.json").read_text(encoding="utf-8"))
        self._heads: dict[str, object] = {}
        self.dataset_id = self.manifest["dataset_id"]
        self.version = self.manifest["artifact_version"]
        self.labels = self.manifest["outcome_scale"]["labels"]
        self.scale_kind = self.manifest["outcome_scale"]["kind"]
        # how one predicted grade is taken from the grade probabilities (chosen at training; older artifacts: argmax)
        self.grade_rule = self.manifest.get("grade_summary_rule", {}).get("rule", "argmax")
        self.feature_info = {f.name: f for f in _base_features() + TERM_FEATURE_INFO}

    # ------------------------------------------------------------------ helpers
    def head(self, name: str):
        if name not in self._heads:
            f = self.dir / "heads" / f"{name}.joblib"
            self._heads[name] = joblib.load(f) if f.exists() else None
        return self._heads[name]

    def head_meta(self, target: str, k: int) -> dict | None:
        return self.manifest["heads"].get(f"{target}_w{k}")

    @property
    def checkpoints(self) -> list[int]:
        return list(self.manifest["checkpoints"])

    def validation_scope(self) -> str:
        sp = self.manifest["split"]
        if self.manifest["is_synthetic"]:
            return f"SYNTHETIC sample only (held-out synthetic term {', '.join(sp['test'])}). Not real students; not validated for any institution."
        if self.manifest["mode"] == "public":
            held = (f"{len(sp['test'])} whole courses held out within one semester" if sp.get("unit") == "course"
                    else f"held-out term {', '.join(sp['test'])}")
            return (f"Public-data demonstration on {self.dataset_id} ({held}). "
                    "Not validated for AURAK students; outcomes are dataset-specific.")
        return f"Institutional model, held-out term {', '.join(sp['test'])}. Review the model card before use."

    def target_support(self) -> dict:
        out = {}
        for t, s in self.manifest["targets"].items():
            enabled = s["supported"]
            reason = s["reason"]
            if t == "risk_gpa" and enabled and not self.settings.risk.secondary_event_enabled:
                enabled, reason = False, "Secondary GPA-threshold event disabled in settings."
            out[t] = {**s, "enabled": enabled, "reason": reason}
        return out

    def disabled_reason(self) -> str | None:
        if not self.settings.predictions_enabled:
            return "Predictions are switched off in settings."
        if self.manifest["mode"] == "institutional" and not self.settings.institutional_ready:
            return "Institutional predictions are disabled until the data-use approval is recorded in settings."
        if self.settings.active_dataset != self.dataset_id:
            return f"The active dataset in settings ({self.settings.active_dataset}) does not match this model ({self.dataset_id})."
        return None

    @property
    def training_deadline(self) -> int | None:
        """The withdrawal deadline the labels were built with (not whatever settings say now)."""
        return self.manifest.get("dataset_withdrawal_deadline_week")

    def settings_drift(self) -> list[str]:
        """Settings that define labels or features but were changed after training (the model does not follow them)."""
        out = []
        cal = self.manifest.get("calendar", {})
        now = self.settings.calendar
        if self.dataset_id in ("synthetic", "institutional"):
            if cal.get("withdrawal_deadline_week") != now.withdrawal_deadline_week:
                out.append(f"The withdrawal deadline changed after training (model: week {cal.get('withdrawal_deadline_week')}, settings: week "
                           f"{now.withdrawal_deadline_week}); the risk event still follows the training value. Retrain to apply it.")
            if cal.get("final_exam_week") != now.final_exam_week or cal.get("score_release_lag_days") != now.score_release_lag_days:
                out.append("The final-exam week or score release lag changed after training; retrain so features follow the new calendar.")
        return out

    def event_definition(self, k: int) -> str:
        if self.dataset_id in ("synthetic", "institutional"):
            dl = self.training_deadline
            if dl is None:
                return "Final grade F, or a withdrawal (W) recorded after this checkpoint."
            if not withdrawal_open_after(k, dl):
                return (f"Final grade F (the withdrawal period closed at the end of week {dl}, "
                        "so withdrawal is no longer possible after this checkpoint).")
            return f"Final grade F, or a withdrawal (W) recorded after this checkpoint and before the end of week {dl}."
        return self.manifest["label_definitions"]["risk_fw"]

    def withdrawal_possible_after(self, k: int) -> bool:
        if not self.manifest.get("has_withdrawals", True):
            return False
        return withdrawal_open_after(k, self.training_deadline)

    def withdrawal_window(self, k: int) -> dict:
        if self.dataset_id in ("synthetic", "institutional"):
            dl = self.training_deadline
            return {"applies": True, "deadline_week": dl, "open_after_checkpoint": withdrawal_open_after(k, dl),
                    "status": self.settings.calendar.withdrawal_deadline_status}
        return {"applies": False, "note": "This dataset has no institutional withdrawal deadline."}

    def no_skill(self, target: str, k: int) -> bool:
        meta = self.head_meta(target, k)
        return bool(meta and meta.get("no_skill"))

    def usual_rate(self, k: int) -> float | None:
        """Risk-event rate in the training terms at checkpoint k (known before the term starts)."""
        info = self.evaluation.get("checkpoints", {}).get(str(k), {}).get("heads", {}).get("risk_fw", {}).get("info", {})
        r = info.get("train_event_rate")
        return float(r) if r is not None else None

    def elevated_cutoff(self, k: int) -> float:
        return self.settings.risk.elevated_cutoff(self.usual_rate(k))

    def tier_rule(self, k: int, cap: int, n: int) -> str:
        cut, thr = self.elevated_cutoff(k), self.settings.risk.elevated_threshold
        why = (f" (the configured {thr:.0%} is above what this rare outcome reaches, so Elevated starts at "
               f"{self.settings.risk.elevated_relative_multiplier:g} x the usual rate of {self.usual_rate(k):.1%})" if cut < thr else "")
        return (f"High = top {cap} of {n} in this cohort with p >= {cut:.3f}; Elevated = p >= {cut:.3f}{why}. Provisional thresholds.")

    def explain_feature(self, name: str) -> dict:
        ctx = {"prior_attempts": "prior", "highest_education_level": "prior", "studied_credits": "context", "course_id": "course",
               "faculty": "course"}
        if name in ctx:
            return {"label": name.replace("_", " "), "group": ctx[name], "controllable": False}
        f = self.feature_info.get(name)
        if name.startswith("lms_") and f is None:
            return {"label": f"LMS activity: {name[4:]}", "group": "lms", "controllable": True}
        if f is None:
            return {"label": name.replace("_", " "), "group": "other", "controllable": False}
        return {"label": f.description, "group": f.group, "controllable": f.controllable}

    # ------------------------------------------------------------------ prediction
    def predict(self, snap: pd.DataFrame, checkpoint: int, explain: bool = False, tiers_by: list[str] | None = None) -> list[dict]:
        k = int(checkpoint)
        now = datetime.now(UTC).isoformat(timespec="seconds")
        disabled = self.disabled_reason()
        support = self.target_support()
        df = snap.reset_index(drop=True)
        n = len(df)
        warnings_per_row: list[list[str]] = [[] for _ in range(n)]
        insuff = df["insufficient_history"].astype(bool).values if "insufficient_history" in df.columns else np.zeros(n, bool)
        results: dict[str, list[dict[str, Any]]] = {}

        def check_inputs(meta: dict) -> None:
            feats = meta["numeric_features"] + meta["categorical_features"]
            missing = [f for f in feats if f not in df.columns]
            if missing:
                for w in warnings_per_row:
                    w.append(f"{len(missing)} model feature(s) absent from the input and treated as missing: {', '.join(missing[:6])}")
            for f, (lo, hi) in meta.get("training_ranges", {}).items():
                if f in df.columns and np.isfinite(lo) and np.isfinite(hi):
                    v = pd.to_numeric(df[f], errors="coerce").values
                    pad = 0.1 * (hi - lo) if hi > lo else abs(hi) * 0.1 + 1
                    bad = (v < lo - pad) | (v > hi + pad)
                    for i in np.where(bad)[0]:
                        warnings_per_row[i].append(f"'{f}' is outside the range seen in training")

        # risk: fail or withdraw
        out_risk: list[dict[str, Any]] = [{} for _ in range(n)]
        if disabled or not support["risk_fw"]["enabled"]:
            status = "disabled" if disabled else "unsupported"
            out_risk = [{"status": status, "reason": disabled or support["risk_fw"]["reason"]} for _ in range(n)]
        else:
            meta = self.head_meta("risk_fw", k)
            head = self.head(f"risk_fw_w{k}")
            if meta is None or head is None:
                out_risk = [{"status": "no_model", "reason": f"No risk model for week {k}."} for _ in range(n)]
            else:
                check_inputs(meta)
                sel = meta["selected_model"]
                ns = bool(meta.get("no_skill"))
                p = head.predict_proba(df, sel)
                base = head.predict_proba(df, "B0")
                ex = head.explain(df, sel) if explain and not ns else [[] for _ in range(n)]
                for i in range(n):
                    if insuff[i] or ns:
                        out_risk[i] = {"status": "insufficient_history" if insuff[i] else "no_signal", "kind": support["risk_fw"]["kind"],
                                       "event_definition": self.event_definition(k),
                                       "course_baseline_probability": float(base[i]),
                                       "note": ("No prior record, admission data or registration context exists for this student at week 0. "
                                                "The value shown is the course's historical rate, not an individual prediction.") if insuff[i] else
                                               (f"No model ranked students better than chance on the calibration term at week {k}, so no "
                                                "individual risk is shown. The value is the B0 baseline (a historical rate), not an individual prediction.")}
                    else:
                        out_risk[i] = {"status": "ok", "kind": support["risk_fw"]["kind"], "event_definition": self.event_definition(k),
                                       "probability": float(p[i]), "calibrated": head.is_calibrated(sel),
                                       "calibration_method": ("empirical event rate (B0 baseline)" if sel == "B0"
                                                              else getattr(head, "calibration_notes", {}).get(sel, head.info.get("calibration_method"))),
                                       "model": sel, "withdrawal_window": self.withdrawal_window(k),
                                       "top_factors": group_factors([{**f, **self.explain_feature(f["feature"])} for f in ex[i]])}
                ok = np.array([r["status"] == "ok" for r in out_risk])
                by = [c for c in (tiers_by or ["term_id"]) if c in df.columns]
                groups = df.groupby(by).indices if by else {"all": np.arange(n)}  # tiers are relative to a cohort
                for _, idx in groups.items():
                    idx = np.array([i for i in idx if ok[i]])
                    if not len(idx):
                        continue
                    tiers, cap = assign_tiers(p[idx], self.settings, self.usual_rate(k))
                    for j, i in enumerate(idx):
                        out_risk[i].update({"tier": str(tiers[j]), "tier_status": self.settings.risk.tiers_status,
                                            "tier_rule": self.tier_rule(k, cap, len(idx))})
        results["risk_fw"] = out_risk

        # letter / ordinal
        out_letter: list[dict[str, Any]] = [{} for _ in range(n)]
        if disabled or not support["letter"]["enabled"]:
            out_letter = [{"status": "disabled" if disabled else "unsupported", "reason": disabled or support["letter"]["reason"]} for _ in range(n)]
        else:
            meta = self.head_meta("letter", k)
            head = self.head(f"letter_w{k}")
            if meta is None or head is None:
                out_letter = [{"status": "no_model", "reason": f"No grade model for week {k}."} for _ in range(n)]
            else:
                sel = meta["selected_model"]
                ns = bool(meta.get("no_skill"))
                P = head.predict_proba(df, sel)
                Pb = head.predict_proba(df, "B0")
                passing = [i for i, lab in enumerate(self.labels) if lab not in self.manifest["outcome_scale"]["failing_labels"]]
                c_idx = self.labels.index("C") if "C" in self.labels else (passing[0] if passing else 0)
                for i in range(n):
                    baseline = bool(insuff[i] or ns)
                    probs = Pb[i] if baseline else P[i]
                    rec = {"status": "insufficient_history" if insuff[i] else ("no_signal" if ns else "ok"), "kind": support["letter"]["kind"],
                           "definition": support["letter"]["definition"], "scale": self.labels,
                           "probabilities": {lab: float(probs[j]) for j, lab in enumerate(self.labels)},
                           "most_likely": self.labels[int(np.argmax(probs))], "model": "B0 course baseline" if baseline else sel,
                           "predicted_grade": self.labels[int(summarise_grades(probs[None, :], self.grade_rule)[0])],
                           "grade_rule": self.grade_rule,
                           "band_fallback": bool(head.info.get("sparse_band_fallback", False))}
                    T = None if baseline else getattr(head, "temperatures", {}).get(sel)
                    rec["calibration"] = ("baseline grade mix (not rescaled)" if baseline else
                                          f"temperature-scaled on the calibration term (T = {T:.2f})" if T is not None else
                                          "not rescaled (temperature 1 was best on the calibration term)")
                    if self.scale_kind == "true":
                        rec["p_C_or_better"] = float(probs[c_idx:].sum())
                    else:
                        rec["p_passing"] = float(probs[passing].sum()) if passing else None
                    if self.withdrawal_possible_after(k):
                        rec["conditional_note"] = ("Grade probabilities assume the student completes the course; a withdrawal after this "
                                                   "checkpoint is still possible and is covered by the at-risk score, not by these probabilities.")
                    out_letter[i] = rec
        results["letter"] = out_letter

        # score proxy
        out_score: list[dict[str, Any]] = [{} for _ in range(n)]
        if disabled or not support["score_proxy"]["enabled"]:
            out_score = [{"status": "disabled" if disabled else "unsupported", "reason": disabled or support["score_proxy"]["reason"]} for _ in range(n)]
        else:
            meta = self.head_meta("score_proxy", k)
            head = self.head(f"score_proxy_w{k}")
            if meta is None or head is None:
                out_score = [{"status": "no_model"} for _ in range(n)]
            else:
                sel = meta["selected_model"]
                pt, lo, hi = head.predict(df, sel)
                ns = bool(meta.get("no_skill"))
                for i in range(n):
                    if ns:
                        out_score[i] = {"status": "no_signal", "kind": support["score_proxy"]["kind"], "definition": support["score_proxy"]["definition"],
                                        "value": None, "interval": None, "model": sel,
                                        "note": f"No model predicted better than the training mean on the calibration term at week {k}."}
                        continue
                    out_score[i] = {"status": "ok", "kind": support["score_proxy"]["kind"], "definition": support["score_proxy"]["definition"],
                                    "value": float(pt[i]), "interval": [float(lo[i]), float(hi[i])],
                                    "nominal_coverage": self.settings.model.interval_coverage, "model": sel}
        results["score_proxy"] = out_score

        # term-level GPA heads (aggregate the batch rows to student-term)
        gpa_rows = self._term_predictions(df, k, disabled, support)
        drift = self.settings_drift()
        recs = []
        for i in range(n):
            r = df.iloc[i]
            key = (str(r.get("student_id")), str(r.get("term_id")))
            g = gpa_rows.get(key, {"term_gpa": {"status": "unsupported"}, "risk_gpa": {"status": "unsupported"}})
            recs.append({
                "enrollment_id": str(r.get("enrollment_id")), "student_id": str(r.get("student_id")),
                "course_id": str(r.get("course_id")), "term_id": str(r.get("term_id")), "checkpoint": k, "predicted_at": now,
                "dataset_id": self.dataset_id, "mode": self.manifest["mode"], "is_synthetic": self.manifest["is_synthetic"],
                "model_version": self.version, "validation_scope": self.validation_scope(),
                "outputs": {"risk_fw": results["risk_fw"][i], "letter": results["letter"][i], "score_proxy": results["score_proxy"][i],
                            "term_gpa": g["term_gpa"], "risk_gpa": g["risk_gpa"]},
                "warnings": sorted(set(warnings_per_row[i])) + drift
                            + (["Week 0 with no individual history: course baseline only."] if insuff[i] else []),
                "advisory_notice": "Support signal for a human advisor. Not a diagnosis or a decision about the student.",
            })
        return recs

    def _term_predictions(self, df: pd.DataFrame, k: int, disabled: str | None, support: dict) -> dict:
        out: dict = {}
        if disabled or not support["term_gpa"]["enabled"]:
            st = "disabled" if disabled else "unsupported"
            reason = disabled or support["term_gpa"]["reason"]
            sids = df["student_id"].astype(str) if "student_id" in df.columns else pd.Series([""] * len(df))
            tids = df["term_id"].astype(str) if "term_id" in df.columns else pd.Series([""] * len(df))
            for key in set(zip(sids, tids, strict=True)):
                out[key] = {"term_gpa": {"status": st, "reason": reason},
                            "risk_gpa": {"status": st if not support["risk_gpa"]["enabled"] or disabled else "unsupported",
                                         "reason": disabled or support["risk_gpa"]["reason"]}}
            return out
        from .features import aggregate_student_term
        need = {"credits", "prior_cgpa", "prior_credits", "prior_fail_rate", "admission_score", "cw_score_on_due", "cw_n_missing",
                "insufficient_history", "dataset_id", "checkpoint", "term_order"} | set(TERM_MEAN_COLS)
        d = df.copy()
        for c in need:
            if c not in d.columns:
                d[c] = np.nan if c not in ("dataset_id", "checkpoint") else (self.dataset_id if c == "dataset_id" else k)
        st, _ = aggregate_student_term(d, None, None, 0)  # n_withdrawn_to_date unknown in a batch -> 0
        meta = self.head_meta("term_gpa", k)
        head = self.head(f"term_gpa_w{k}")
        rmeta = self.head_meta("risk_gpa", k)
        rhead = self.head(f"risk_gpa_w{k}")
        if meta is None or head is None:
            return {(r.student_id, r.term_id): {"term_gpa": {"status": "no_model"}, "risk_gpa": {"status": "no_model"}} for r in st.itertuples()}
        sel = meta["selected_model"]
        gpa_ns = bool(meta.get("no_skill"))
        pt, lo, hi = head.predict(st, sel)
        base_pt = head.predict(st, "B0")[0]  # prior-CGPA rule, or the training-term mean GPA when there is no history
        rp = rhead.predict_proba(st, rmeta["selected_model"]) if (rhead is not None and rmeta is not None and support["risk_gpa"]["enabled"]) else None
        rp_base = rhead.predict_proba(st, "B0") if rp is not None else None
        risk_ns = bool(rmeta and rmeta.get("no_skill"))
        for i, r in enumerate(st.itertuples()):
            ins = bool(r.insufficient_history)
            withheld = ins or gpa_ns
            gp = {"status": "insufficient_history" if ins else ("no_signal" if gpa_ns else "ok"), "kind": support["term_gpa"]["kind"],
                  "definition": support["term_gpa"]["definition"], "value": None if withheld else float(pt[i]),
                  "interval": None if withheld else [float(lo[i]), float(hi[i])], "nominal_coverage": self.settings.model.interval_coverage,
                  "model": sel, "courses_in_input": int(r.n_courses),
                  "note": "Computed from the courses present in this input for this student and term."}
            if withheld:
                gp["baseline_value"] = float(base_pt[i])
                gp["note"] = ("No prior record or admission data at week 0: the baseline is the training terms' mean term GPA, "
                              "not an individual prediction." if ins else
                              f"No model beat the training-mean GPA on the calibration term at week {k}; the baseline is shown instead.")
            if rp is not None and rmeta is not None and rp_base is not None:
                withheld_r = ins or risk_ns
                rg: dict[str, Any] = {"status": "insufficient_history" if ins else ("no_signal" if risk_ns else "ok"), "kind": "true",
                      "event_definition": f"Term GPA below {self.manifest['risk_config_at_training']['gpa_threshold']:.2f}",
                      "probability": None if withheld_r else float(rp[i]),
                      "calibrated": rhead.is_calibrated(rmeta["selected_model"]),
                      "model": rmeta["selected_model"]}
                if withheld_r:
                    rg["baseline_probability"] = float(rp_base[i])
                if rmeta.get("info", {}).get("n_train") and self.settings.risk.gpa_threshold != self.manifest["risk_config_at_training"]["gpa_threshold"]:
                    rg["warning"] = "The GPA threshold changed after training; retrain to apply it."
            else:
                rg = {"status": "disabled" if not support["risk_gpa"]["enabled"] else "no_model", "reason": support["risk_gpa"]["reason"]}
            out[(str(r.student_id), str(r.term_id))] = {"term_gpa": gp, "risk_gpa": rg}
        return out

    # ------------------------------------------------------------------ stored data for the dashboard
    def stored(self) -> tuple[pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
        if not hasattr(self, "_stored"):
            preds = pd.read_parquet(self.dir / "predictions.parquet")
            tp = self.dir / "term_predictions.parquet"
            snaps = pd.read_parquet(self.dir / "snapshots.parquet")
            self._stored = (preds, pd.read_parquet(tp) if tp.exists() else None, snaps)
        return self._stored
