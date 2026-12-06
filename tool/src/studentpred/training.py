"""End-to-end training and evaluation: snapshots -> term-forward split -> model ladder per checkpoint and
head -> selection on the calibration term -> one-time test-term evaluation -> versioned artifacts.

Artifacts (artifacts/<dataset>/<version>/):
  manifest.json      dataset, version, split, label definitions, features, selected models, ranges
  evaluation.json    metrics per checkpoint x head x model x split (+ CIs on test), calibration curves,
                     decision curves, confusion matrices, subgroup audit, course-transfer check,
                     new-vs-returning-student breakdown, letter/GPA coherence check, skipped heads
  heads/*.joblib     fitted heads (preprocessing, models, calibrators)
  predictions.parquet, term_predictions.parquet, snapshots.parquet   calibration + test terms (dashboard)
  MODEL_CARD.md      human-readable model card
"""

from __future__ import annotations

import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import SCHEMA_VERSION, __version__, paths
from .adapters import load_dataset
from .config import Settings
from .fairness import subgroup_report
from .features import ASM_PREFIX, RICH_FEATURES, build_snapshots
from .metrics import (
    GRADE_RULES,
    binary_metrics,
    bootstrap_ci,
    calibration_curve,
    decision_curve,
    ordinal_metrics,
    regression_metrics,
    summarise_grades,
)
from .models.heads import OrdinalHead, RegressionHead, RiskHead
from .models.prep import TabularPrep, gbdt_backend, make_gbdt, monotone_vector
from .schema import DatasetBundle
from .service import TIER_HIGH, assign_tiers
from .splits import assign, course_holdout_groups, split_for

MODELS = ["B0", "B1", "C1"]
# Risk heads also try E1, the average of the calibrated B1 and C1 probabilities. Like C1, it is used only if it beats
# every simpler qualifying model by the margin on the calibration term.
RISK_MODELS = MODELS + ["E1", "E2"]  # E2 = average of calibrated B1, C1 and a random forest (H4)
MARGIN = {"risk": ("pr_auc", 0.01, "higher"), "ordinal": ("qwk", 0.01, "higher"), "regression": ("mae", 0.01, "lower_rel")}
MIN_CLASS_ROWS = 5  # a risk head needs at least this many events and non-events in the training terms
TEST_STATUS_NOTE = {
    "development": "DEVELOPMENT TEST: the held-out test term was inspected while the method was being built (design changes were made "
                   "after looking at test-term behaviour), so these test metrics are optimistic. A confirmatory result needs a frozen "
                   "method scored once on data nobody has inspected.",
    "confirmatory": "Confirmatory test: the method was frozen before this test term was scored, and it was scored once.",
}


def _eligible(kind: str, model: str, met: dict, head=None, null_mae: float = np.nan, ref_log_loss: float = np.nan) -> bool:
    """A model may be selected only if it shows skill on the calibration term: it ranks better than chance (risk),
    agrees with the outcome better than chance (ordinal) or beats predicting the training mean (regression).
    A learned risk model must also have passed its calibration check. A learned grade model must also give better
    (calibrated) probabilities than the baseline grade mix, i.e. a lower log loss than B0 on the calibration term."""
    if kind == "risk":
        ok = met.get("roc_auc", np.nan) > 0.5 and met.get("pr_auc", np.nan) > met.get("base_rate", np.nan)
        if model in ("B1", "C1", "E1", "E2"):
            ok = ok and head is not None and head.is_calibrated(model)
        return bool(ok)
    if kind == "ordinal":
        ok = met.get("qwk", np.nan) > 0
        if model in ("B1", "C1"):
            ok = ok and met.get("log_loss", np.nan) < ref_log_loss
        return bool(ok)
    return bool(met.get("mae", np.nan) < null_mae)


def _ordinal_eligibility_notes(cal_metrics: dict[str, dict], ref_log_loss: float) -> dict[str, str]:
    """Why each grade model did or did not qualify on the calibration term (shown in the evaluation and model card)."""
    out = {}
    for m in MODELS:
        met = cal_metrics.get(m, {})
        qwk, ll = met.get("qwk", np.nan), met.get("log_loss", np.nan)
        reasons = []
        if not qwk > 0:
            reasons.append(f"QWK {qwk:.3f} is not above 0")
        if m != "B0" and not ll < ref_log_loss:
            reasons.append(f"log loss {ll:.3f} is not below the grade mix's {ref_log_loss:.3f}")
        out[m] = ("qualifies: " if not reasons else "does not qualify: ") + (
            "; ".join(reasons) if reasons else f"QWK {qwk:.3f}" + ("" if m == "B0" else f", log loss {ll:.3f} vs grade mix {ref_log_loss:.3f}"))
    return out


def _select(kind: str, cal_metrics: dict[str, dict], eligible: set[str] | None = None) -> tuple[str, str, bool]:
    """Returns (selected model, reason, no_skill). Only eligible models compete. C1 must beat the simpler eligible models
    by the margin, then B1 must beat an eligible B0. Risk heads also try E1 (the average of B1 and C1), which replaces
    that choice only if it beats it by the margin. If no model shows skill, B0 is kept but flagged."""
    key, margin, direction = MARGIN[kind]
    elig = set(MODELS) if eligible is None else set(eligible)

    def better(a: str, b: str) -> bool:
        if b not in elig:
            return True
        va, vb = cal_metrics.get(a, {}).get(key, np.nan), cal_metrics.get(b, {}).get(key, np.nan)
        if not np.isfinite(va):
            return False
        if not np.isfinite(vb):
            return True
        return va >= vb + margin if direction == "higher" else va <= vb * (1 - margin)

    if not elig:
        return ("B0", "No model showed skill on the calibration term (none beat chance or a constant prediction); the B0 baseline is "
                      "shown but flagged as having no demonstrated skill, and individual predictions are withheld.", True)
    def why_not(m: str, over: str) -> str:
        return f"{m} did not qualify on the calibration term (see the qualification notes)" if m not in elig else f"{m} did not beat {over} by the margin on {key}"

    def ladder() -> tuple[str, str] | None:
        c1_note = why_not("C1", "the simpler qualifying models")
        if "C1" in elig and better("C1", "B1") and better("C1", "B0"):
            return "C1", f"C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on {key}."
        if "B1" in elig and better("B1", "B0"):
            vs_b0 = "B0 did not qualify" if "B0" not in elig else f"B1 beat B0 by the margin on {key}"
            return "B1", f"{c1_note[0].upper()}{c1_note[1:]}; {vs_b0}."
        if "B0" in elig:
            return "B0", f"Baseline kept: {c1_note}; {why_not('B1', 'B0')}."
        best = next((m for m in ("C1", "B1") if m in elig), None)
        return (best, f"{best} was the only model with skill on the calibration term.") if best else None

    base = ladder()
    if base is None:  # only an ensemble showed skill (elig is not empty)
        only = "E1" if "E1" in elig else "E2"
        return only, f"{only} (an average of calibrated models) was the only model with skill on the calibration term.", False
    sel, reason = base
    # ensembles, in order: each replaces the current choice only if it beats it by the margin on the calibration term
    for ens, desc in (("E1", "the average of the calibrated B1 and C1 probabilities"),
                      ("E2", "the average of the calibrated B1, C1 and random-forest probabilities")):
        if ens not in cal_metrics:
            continue
        if ens in elig and better(ens, sel):
            reason = (f"{ens} ({desc}) beat {sel}, the model that would otherwise be used, by at least the margin on {key} on the "
                      f"calibration term. Without {ens}: {reason}")
            sel = ens
        else:
            note = (f"{ens} ({desc}) did not qualify on the calibration term; " if ens not in elig
                    else f"{ens} ({desc}) did not beat {sel} by the margin on {key}; ")
            reason = note + reason[0].lower() + reason[1:]
    return sel, reason, False


def _risk_light(d: pd.DataFrame) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, p = d["y"].values, d["p"].values
    if len(np.unique(y)) < 2:
        return {}
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "brier": float(np.mean((p - y) ** 2))}


RISK_CI_KEYS = ["pr_auc", "roc_auc", "brier", "calibration_intercept", "calibration_slope", "precision_at_capacity",
                "recall_at_capacity", "net_benefit_at_threshold"]


def _risk_full(settings: Settings):
    def fn(d: pd.DataFrame) -> dict:
        if d["y"].nunique() < 2:
            return {}
        return binary_metrics(d["y"].values, d["p"].values, capacity_for=settings.risk.capacity_for, cohorts=d["term_id"].values,
                              threshold=settings.risk.elevated_threshold)
    return fn


def _ord_light(d: pd.DataFrame, k: int, rule: str = "argmax") -> dict:
    P = np.column_stack([d[f"p{j}"].values for j in range(k)])
    m = ordinal_metrics(d["y"].values.astype(int), P, rule)
    return {key: m[key] for key in ("qwk", "macro_f1", "within_one", "brier", "log_loss", "accuracy")}


def _reg_light(d: pd.DataFrame) -> dict:
    m = regression_metrics(d["y"].values, d["pt"].values, d["lo"].values, d["hi"].values)
    return {key: m[key] for key in ("mae", "rmse", "coverage", "mean_width", "r2")}


def _seen_students(bundle: DatasetBundle, split) -> set[str]:
    """Students with any enrollment in a training or calibration term (or course, for a course split): their other
    records were used in fitting."""
    en = bundle.tables["enrollments"].merge(bundle.tables["offerings"][["offering_id", "term_id", "course_id"]], on="offering_id")
    return set(en[en[split.column].isin(list(split.train) + list(split.calibration))].student_id.astype(str))


def train(dataset_id: str, settings: Settings, bundle: DatasetBundle | None = None, out_root: Path | None = None,
          checkpoints: list[int] | None = None, log=print, bootstrap: int | None = None, course_transfer: bool = True) -> Path:
    t0 = time.time()
    bundle = bundle or load_dataset(dataset_id, settings)
    checkpoints = checkpoints or settings.calendar.checkpoints
    split = split_for(bundle.tables["terms"], bundle.term_split, bundle.course_split)
    backend = gbdt_backend(settings.model.gbdt_backend)
    seed = settings.model.seed
    boots = settings.model.bootstrap_resamples if bootstrap is None else bootstrap
    version = f"{dataset_id}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out = (out_root or paths.ARTIFACT_DIR) / dataset_id / version
    (out / "heads").mkdir(parents=True, exist_ok=True)
    log(f"[train] {dataset_id} -> {out}  backend={backend}  split: {split.describe()}")
    seen = _seen_students(bundle, split)

    scale = bundle.outcome_scale
    letter_scale = scale.kind in ("true", "external")  # letter grades (A-, B+ ...): the 5-band sparse fallback applies
    pts = [(b.min_pct, b.points) for b in settings.grading_scale.bands]
    audit = bundle.table("audit_attributes")
    test_status = settings.model.test_term_status
    manifest: dict = {
        "dataset_id": bundle.dataset_id, "dataset_version": bundle.dataset_version, "mode": bundle.mode,
        "is_synthetic": bundle.is_synthetic, "provenance": bundle.provenance, "licence": bundle.licence,
        "artifact_version": version, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_version": __version__, "schema_version": SCHEMA_VERSION, "gbdt_backend": backend, "seed": seed,
        "python": platform.python_version(), "split": {"train": split.train, "calibration": split.calibration, "test": split.test,
                                                       "unit": split.unit, "description": split.describe()},
        "test_term_status": test_status, "test_term_note": TEST_STATUS_NOTE[test_status],
        "targets": {k: vars(v) for k, v in bundle.targets.items()},
        "outcome_scale": {"labels": scale.labels, "failing_labels": scale.failing_labels, "kind": scale.kind, "name": scale.name,
                          "description": scale.description, "points": scale.points, "absent_fail_labels": scale.absent_fail_labels},
        "calendar": settings.calendar.model_dump(), "dataset_calendar_note": bundle.calendar_note,
        "dataset_withdrawal_deadline_week": bundle.withdrawal_deadline_week,
        "has_withdrawals": bool((bundle.tables["enrollments"].outcome_label.astype(str) == "W").any()),
        "score_release_lag_days": bundle.score_release_lag_days,
        "monotone_constraints": settings.model.monotone_constraints,
        "grading_scale": settings.grading_scale.model_dump(), "risk_config_at_training": settings.risk.model_dump(),
        "notes": bundle.notes, "checkpoints": checkpoints, "heads": {},
        "label_definitions": {
            "risk_fw": bundle.targets["risk_fw"].definition,
            "risk_gpa": f"Term GPA below {settings.risk.gpa_threshold:.2f} ({bundle.targets['risk_gpa'].definition})" if bundle.targets["risk_gpa"].supported else "not supported",
            "letter": bundle.targets["letter"].definition, "term_gpa": bundle.targets["term_gpa"].definition,
            "score_proxy": bundle.targets["score_proxy"].definition,
        },
    }
    evaluation: dict = {"dataset_id": bundle.dataset_id, "artifact_version": version, "is_synthetic": bundle.is_synthetic,
                        "split": manifest["split"], "test_term_status": test_status, "test_term_note": TEST_STATUS_NOTE[test_status],
                        "checkpoints": {}, "notes": []}
    pred_frames, term_pred_frames, snap_frames = [], [], []
    grade_store: dict[int, tuple] = {}  # checkpoint -> (G, head, prediction frame, rows kept, feature notes)
    mono = settings.model.monotone_constraints

    for k in checkpoints:
        tk = time.time()
        snap = build_snapshots(bundle, settings, k)
        E = snap.enrollment.copy()
        E["split"] = assign(E, split)
        E["returning"] = E.student_id.astype(str).isin(seen)
        num, cat = snap.feature_cols, snap.categorical_cols
        if split.unit == "course":
            # every test course is unseen, so course identity cannot transfer; course-level context (e.g. faculty) can
            cat = [c for c in cat if c != "course_id"]
        ck_eval: dict = {"cutoff_day": snap.cutoff, "population": {s: int((E.split == s).sum()) for s in ("train", "calibration", "test")},
                         "insufficient_history": int(E.insufficient_history.sum()),
                         "late_withdrawals_unlabelled": snap.late_withdrawals_unlabelled,
                         "test_returning_students_share": float(E[E.split == "test"].returning.mean()) if (E.split == "test").any() else None,
                         "heads": {}, "skipped_heads": {}}
        keep = E.split.isin(["calibration", "test"])
        P = E.loc[keep, ["dataset_id", "checkpoint", "enrollment_id", "student_id", "course_id", "term_id", "split",
                         "insufficient_history", "y_event_fw", "y_grade_index", "y_final_mark"]].copy()
        letter_test = None

        # ---------------- risk: fail or withdrawal after the checkpoint
        if bundle.targets["risk_fw"].supported:
            R = E[E.y_event_fw.notna()]
            problem = _risk_label_problem(R, "y_event_fw")
            if problem:
                ck_eval["skipped_heads"]["risk_fw"] = problem
            else:
                ev, sel, head = _choose_features("risk", num, k, lambda n, R=R, cat=cat, k=k: _fit_eval_risk(
                    R, "y_event_fw", n, cat, backend, seed, settings, k, boots, f"risk_fw_w{k}", mono))
                ck_eval["heads"]["risk_fw"] = ev
                joblib.dump(head, out / "heads" / f"risk_fw_w{k}.joblib")
                manifest["heads"][f"risk_fw_w{k}"] = _head_manifest("risk_fw", k, head, sel, ev)
                sub = E[keep]
                P["risk_fw_p"] = head.predict_proba(sub, sel)
                for m in RISK_MODELS:
                    P[f"risk_fw_p_{m}"] = head.predict_proba(sub, m)
                # subgroup audit (test term, selected model)
                if len(audit) and settings.fairness.audit_attributes and not ev.get("no_skill"):
                    t = R[R.split == "test"].merge(audit, on="student_id", how="left")
                    t = t.assign(p=head.predict_proba(t, sel), y=t.y_event_fw)
                    # High tier exactly as the dashboard assigns it: capacity applied within each term's cohort
                    t["high"] = False
                    for _, idx in t.groupby("term_id").groups.items():
                        t.loc[idx, "high"] = assign_tiers(t.loc[idx, "p"].values, settings)[0] == TIER_HIGH
                    ev["fairness"] = subgroup_report(t, "y", "p", settings.fairness.audit_attributes, settings.risk.elevated_threshold,
                                                     settings.fairness.min_group_size, settings.fairness.min_group_events, high_col="high")
                if course_transfer and split.unit == "term" and k in (4, 8) and R.course_id.nunique() >= 4:  # a course split already holds courses out
                    ev["course_transfer"] = _course_transfer(R, head.prep.numeric, cat, backend, seed, head, mono)

        # ---------------- ordinal letter / proxy scale (graded rows only)
        if bundle.targets["letter"].supported:
            G = E[E.y_grade_index.notna()]
            n_tr, n_cal = int((G.split == "train").sum()), int((G.split == "calibration").sum())
            n_cls = G[G.split == "train"].y_grade_index.nunique()
            if n_tr <= 50 or n_cal <= 10 or n_cls < 2:
                ck_eval["skipped_heads"]["letter"] = (f"too few graded rows to fit the grade head ({n_tr} training, {n_cal} calibration, "
                                                      f"{n_cls} grade(s) observed; need more than 50, more than 10 and at least 2)")
            else:
                ev, sel, head = _choose_features("ordinal", num, k, lambda n, G=G, cat=cat: _fit_eval_ordinal(
                    G, n, cat, backend, seed, settings, scale, letter_scale, boots, mono))
                ck_eval["heads"]["letter"] = ev
                joblib.dump(head, out / "heads" / f"letter_w{k}.joblib")
                manifest["heads"][f"letter_w{k}"] = _head_manifest("letter", k, head, sel, ev)
                probs = head.predict_proba(E[keep], sel)
                for j in range(len(scale.labels)):
                    P[f"letter_p_{j}"] = probs[:, j]
                letter_test = (E[E.split == "test"], head.predict_proba(E[E.split == "test"], sel))
                grade_store[k] = (G, head, P, E[keep], {x: ev[x] for x in ("feature_set", "feature_choice") if x in ev})

        # ---------------- score proxy regression (OULAD)
        if bundle.targets["score_proxy"].supported:
            R2 = E[E.y_final_mark.notna() & E.y_event_fw.notna()]
            R2 = R2[R2.y_withdrawn == 0] if "y_withdrawn" in R2.columns else R2
            problem = _regression_problem(R2)
            if problem:
                ck_eval["skipped_heads"]["score_proxy"] = problem
            else:
                ev, sel, head = _choose_features("regression", num, k, lambda n, R2=R2, cat=cat: _fit_eval_regression(
                    R2, "y_final_mark", n, cat, backend, seed, settings, (0.0, 100.0), "score", None, boots, "score_proxy", mono))
                ck_eval["heads"]["score_proxy"] = ev
                joblib.dump(head, out / "heads" / f"score_proxy_w{k}.joblib")
                manifest["heads"][f"score_proxy_w{k}"] = _head_manifest("score_proxy", k, head, sel, ev)
                pt, lo, hi = head.predict(E[keep], sel)
                P["score_proxy_pt"], P["score_proxy_lo"], P["score_proxy_hi"] = pt, lo, hi

        # ---------------- term-level heads: GPA regression and GPA-below-threshold risk
        if snap.student_term is not None and bundle.targets["term_gpa"].supported:
            S = snap.student_term.copy()
            S["split"] = assign(S, split)
            S["returning"] = S.student_id.astype(str).isin(seen)
            S = S[S.y_term_gpa.notna()]
            tnum = snap.term_feature_cols
            top = max(b.points for b in settings.grading_scale.bands)
            problem = _regression_problem(S)
            if problem:
                ck_eval["skipped_heads"]["term_gpa"] = problem
            else:
                ev, sel, head = _fit_eval_regression(S, "y_term_gpa", tnum, [], backend, seed, settings, (0.0, top), "gpa", pts, boots,
                                                     "term_gpa", mono)
                ck_eval["heads"]["term_gpa"] = ev
                joblib.dump(head, out / "heads" / f"term_gpa_w{k}.joblib")
                manifest["heads"][f"term_gpa_w{k}"] = _head_manifest("term_gpa", k, head, sel, ev)
                TP = S[S.split.isin(["calibration", "test"])][["dataset_id", "checkpoint", "student_id", "term_id", "split",
                                                                "insufficient_history", "y_term_gpa"]].copy()
                sub = S[S.split.isin(["calibration", "test"])]
                TP["gpa_pt"], TP["gpa_lo"], TP["gpa_hi"] = head.predict(sub, sel)
                TP["gpa_baseline"] = head.predict(sub, "B0")[0]
                if bundle.targets["risk_gpa"].supported and settings.risk.secondary_event_enabled:
                    S["y_gpa_below"] = (S.y_term_gpa < settings.risk.gpa_threshold).astype(float)
                    problem = _risk_label_problem(S, "y_gpa_below")
                    if problem:
                        ck_eval["skipped_heads"]["risk_gpa"] = problem
                    else:
                        ev2, sel2, head2 = _fit_eval_risk(S, "y_gpa_below", tnum, [], backend, seed, settings, k, boots, f"risk_gpa_w{k}",
                                                          mono, cohort_col="term_id")
                        ck_eval["heads"]["risk_gpa"] = ev2
                        joblib.dump(head2, out / "heads" / f"risk_gpa_w{k}.joblib")
                        manifest["heads"][f"risk_gpa_w{k}"] = _head_manifest("risk_gpa", k, head2, sel2, ev2)
                        TP["risk_gpa_p"] = head2.predict_proba(sub, sel2)
                        TP["y_gpa_below"] = S.loc[sub.index, "y_gpa_below"]
                if letter_test is not None and scale.points:
                    ck_eval["coherence"] = _coherence(letter_test, scale, bundle, TP[TP.split == "test"])
                term_pred_frames.append(TP)
                snap_frames.append(("term", S[S.split.isin(["calibration", "test"])].drop(columns=["split", "returning"])))

        pred_frames.append(P)
        snap_frames.append(("enr", E[keep].drop(columns=["split", "returning"])))
        evaluation["checkpoints"][str(k)] = ck_eval
        log(f"[train]   week {k}: population {ck_eval['population']}  heads {sorted(ck_eval['heads'])}"
            + (f"  skipped {sorted(ck_eval['skipped_heads'])}" if ck_eval["skipped_heads"] else "") + f"  ({time.time() - tk:.1f}s)")

    # ---------------- grade summary rule (H3b): chosen once per dataset on the calibration term, then grade heads re-scored
    cal_qwk = [ev["checkpoints"][str(k)]["heads"]["letter"]["models"][m]["calibration"]["qwk_by_rule"]
               for k in grade_store for ev in [evaluation] for m in ("B1", "C1")
               if "qwk_by_rule" in ev["checkpoints"][str(k)]["heads"]["letter"]["models"][m].get("calibration", {})]
    rule, rule_means = choose_grade_rule(cal_qwk)
    manifest["grade_summary_rule"] = {"rule": rule, "calibration_mean_qwk": rule_means,
                                      "description": "How one predicted grade is taken from the grade probabilities (argmax = most likely; "
                                                     "median; expected = rounded probability-weighted mean). Chosen on the calibration term."}
    evaluation["grade_summary_rule"] = manifest["grade_summary_rule"]
    if rule != "argmax":
        for k, (G, head, P, rows, notes) in grade_store.items():
            ev_k, sel_k = _eval_ordinal(head, G, scale, boots, seed, rule)
            ev_k.update(notes)
            evaluation["checkpoints"][str(k)]["heads"]["letter"] = ev_k
            manifest["heads"][f"letter_w{k}"] = _head_manifest("letter", k, head, sel_k, ev_k)
            probs = head.predict_proba(rows, sel_k)
            for j in range(len(scale.labels)):
                P[f"letter_p_{j}"] = probs[:, j]
        log(f"[train] grade summary rule: {rule} (calibration mean QWK {', '.join(f'{r} {v:.3f}' for r, v in rule_means.items())})")

    pd.concat(pred_frames, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    if term_pred_frames:
        pd.concat(term_pred_frames, ignore_index=True).to_parquet(out / "term_predictions.parquet", index=False)
    enr = [f for kind, f in snap_frames if kind == "enr"]
    pd.concat(enr, ignore_index=True).to_parquet(out / "snapshots.parquet", index=False)
    terms_snap = [f for kind, f in snap_frames if kind == "term"]
    if terms_snap:
        pd.concat(terms_snap, ignore_index=True).to_parquet(out / "term_snapshots.parquet", index=False)
    if len(audit):
        audit.to_parquet(out / "audit_attributes.parquet", index=False)  # audit only, never used as model input
    manifest["training_seconds"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2, default=_json_default), encoding="utf-8")
    from .modelcard import write_model_card
    write_model_card(out)
    (out.parent / "LATEST").write_text(version, encoding="utf-8")
    log(f"[train] done in {time.time() - t0:.0f}s -> {out}")
    return out


# Candidate feature sets the tool itself may choose from. Phase 4 (research/experiments/PHASE4_RESULTS.md) tested adding the
# assessment-detail sets under a pre-registered rule; they were NOT adopted, so the tool keeps its pre-Phase 4 candidates.
# The assessment-detail sets stay available to the literature replica (replica.POOLS["widened"]) for research only.
TOOL_FEATURE_SETS = ("standard", "standard + weekly patterns")


def feature_sets(num: list[str]) -> list[tuple[str, list[str]]]:
    """Candidate feature sets for a head: standard, and the standard set plus each richer family (weekly patterns,
    assessment detail) and both. Shared with the literature replica so both use exactly the same candidates."""
    rich = {f for f in num if f in RICH_FEATURES}
    asm = {f for f in num if f.startswith(ASM_PREFIX)}

    def keep(*drop: set[str]) -> list[str]:  # every set keeps the snapshot's column order (tree column sampling depends on it)
        return [f for f in num if not any(f in d for d in drop)]
    sets = [("standard", keep(rich, asm))]
    if rich:
        sets.append(("standard + weekly patterns", keep(asm)))
    if asm:
        sets.append(("standard + assessment detail", keep(rich)))
    if rich and asm:
        sets.append(("standard + assessment detail + weekly patterns", keep()))
    return sets


def choose_feature_set(kind: str, scores: list[tuple[str, float, bool]]) -> str:
    """Pick among (set name, calibration score of its selected model, no_skill), the first entry being the standard set.
    A richer set qualifies only if it beats the standard set by the selection margin (the rule that keeps a more complex
    model); among qualifying sets the best score wins; otherwise the standard set is kept."""
    key, margin, direction = MARGIN[kind]
    better = (lambda a, b: a >= b + margin) if direction == "higher" else (lambda a, b: a <= b * (1 - margin))
    name0, s0, ns0 = scores[0]
    ok = [(n, s) for n, s, ns in scores[1:] if not ns and np.isfinite(s) and (ns0 or not np.isfinite(s0) or better(s, s0))]
    if not ok:
        return name0
    return (max if direction == "higher" else min)(ok, key=lambda t: t[1])[0]


# Phase 4b research rule (research/experiments/PHASE4B_RESULTS.md): tested and NOT adopted, because it failed the term-forward
# guard. The tool never calls it; it is kept for experiments/phase4b_decision.py and its unit test.
PAIRED_RESAMPLES, PAIRED_SEED, PAIRED_QUANTILE = 500, 0, 0.05


def paired_gain_lower(y, groups, p_new, p_ref, n: int = PAIRED_RESAMPLES, seed: int = PAIRED_SEED,
                      q: float = PAIRED_QUANTILE) -> float:
    """Lower q-quantile of the PR-AUC gain (p_new minus p_ref) over a paired bootstrap of the calibration rows that
    resamples whole students. With the same groups and seed every candidate sees the same resampled students."""
    from sklearn.metrics import average_precision_score
    y = np.asarray(y).astype(int)
    p_new, p_ref = np.asarray(p_new, float), np.asarray(p_ref, float)
    g = pd.Series(np.asarray(groups).astype(str))
    idx = list(g.groupby(g, sort=True).indices.values())
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        rows = np.concatenate([idx[i] for i in rng.integers(0, len(idx), len(idx))])
        yy = y[rows]
        if yy.min() == yy.max():
            continue
        d.append(average_precision_score(yy, p_new[rows]) - average_precision_score(yy, p_ref[rows]))
    return float(np.quantile(d, q)) if d else float("nan")


def choose_feature_set_paired(cands: list[tuple[str, np.ndarray, float, bool]], y, groups) -> tuple[str, dict[str, float]]:
    """Phase 4b rule for risk heads. cands = (set name, calibration predictions of its selected model, calibration PR-AUC,
    no_skill), the standard set first. A richer set with skill qualifies if the paired student bootstrap puts the lower 5%
    bound of its PR-AUC gain over the standard set above 0; the qualifying set with the best PR-AUC wins; otherwise the
    standard set is kept. Returns (chosen set, lower bound per richer set)."""
    name0, p0, s0, ns0 = cands[0]
    lower: dict[str, float] = {}
    ok: list[tuple[str, float]] = []
    for name, p, s, ns in cands[1:]:
        if ns or not np.isfinite(s):
            continue
        if ns0 or not np.isfinite(s0):
            ok.append((name, s))
            continue
        lower[name] = paired_gain_lower(y, groups, p, p0)
        if lower[name] > 0:
            ok.append((name, s))
    return (max(ok, key=lambda t: t[1])[0] if ok else name0), lower


def _choose_features(kind: str, num: list[str], k: int, fit):
    """Fit a head with every candidate feature set (from week 1 on; week 0 uses the standard set) and keep the one chosen
    by choose_feature_set on the calibration term. Returns (evaluation, selected model, head)."""
    sets = [s for s in feature_sets(num) if s[0] in TOOL_FEATURE_SETS]
    if k == 0 or len(sets) == 1:
        ev, sel, head = fit(sets[0][1])
        ev["feature_set"] = "standard"
        return ev, sel, head
    key = MARGIN[kind][0]
    fits = {name: fit(cols) for name, cols in sets}
    scores = [(name, float(ev["models"][sel].get("calibration", {}).get(key, np.nan)), bool(ev.get("no_skill")))
              for name, (ev, sel, _h) in fits.items()]
    chosen = choose_feature_set(kind, scores)
    detail = "; ".join(f"{n} ({fits[n][1]}) {s:.4f}" for n, s, _ in scores)
    note = (f"Calibration-term {key} of each feature set's selected model: {detail}. "
            + (f"'{chosen}' kept, because it beat the standard set by the margin and scored best."
               if chosen != "standard" else "standard features kept, because the richer sets did not beat them by the margin."))
    ev, sel, head = fits[chosen]
    ev["feature_set"] = chosen
    ev["feature_choice"] = note
    return ev, sel, head


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return str(o)


def _risk_label_problem(D: pd.DataFrame, ycol: str) -> str | None:
    tr = D[D.split == "train"]
    ev = int(tr[ycol].sum())
    non = int(len(tr) - ev)
    if ev < MIN_CLASS_ROWS or non < MIN_CLASS_ROWS:
        return (f"not enough of both outcomes in the training terms at this checkpoint ({ev} events, {non} non-events; "
                f"at least {MIN_CLASS_ROWS} of each are needed)")
    if not (D.split == "calibration").any():
        return "no calibration-term rows at this checkpoint"
    return None


def _regression_problem(D: pd.DataFrame) -> str | None:
    n_tr, n_cal = int((D.split == "train").sum()), int((D.split == "calibration").sum())
    if n_tr < 30 or n_cal < 10:
        return f"too few rows to fit and calibrate the interval model ({n_tr} training, {n_cal} calibration; need 30 and 10)"
    return None


def _head_manifest(target: str, k: int, head, selected: str, ev: dict) -> dict:
    prep = head.prep
    return {"target": target, "checkpoint": k, "selected_model": selected, "selection_reason": ev.get("selection_reason", ""),
            "no_skill": bool(ev.get("no_skill", False)),
            "numeric_features": prep.numeric, "categorical_features": prep.categorical,
            "training_ranges": prep.ranges, "categories": prep.categories, "info": head.info}


def _split_frames(D: pd.DataFrame):
    return D[D.split == "train"], D[D.split == "calibration"], D[D.split == "test"]


def _by_history(te: pd.DataFrame, metric_fn) -> dict:
    """Selected-model test metrics separately for students new to the data and students with earlier
    training/calibration-term records (term-forward splits let returning students appear on both sides)."""
    out = {}
    for name, part in (("new_students", te[~te.returning]), ("returning_students", te[te.returning])):
        if len(part) >= 30:
            out[name] = {"n": int(len(part)), "students": int(part.student_id.nunique()), **metric_fn(part)}
        else:
            out[name] = {"n": int(len(part)), "note": "fewer than 30 rows; not reported"}
    return out


def _fit_eval_risk(D: pd.DataFrame, ycol: str, num, cat, backend, seed, settings: Settings, k: int, boots: int, name: str,
                   mono: bool, cohort_col: str = "term_id"):
    tr, cal, te = _split_frames(D)
    head = RiskHead(name, num, cat, backend, seed, k, monotone=mono).fit(tr, tr[ycol].values, tr.student_id, cal, cal[ycol].values,
                                                                         settings.model.tuning, settings.model.calibration_method)
    ev: dict = {"kind": "risk", "label": ycol, "models": {}}
    cal_metrics = {}
    for m in RISK_MODELS:
        ev["models"][m] = {}
        for sname, d in (("train", tr), ("calibration", cal), ("test", te)):
            if not len(d):
                continue
            p = head.predict_proba(d, m)
            met = binary_metrics(d[ycol].values, p, capacity_for=settings.risk.capacity_for, cohorts=d[cohort_col].values,
                                 threshold=settings.risk.elevated_threshold)
            if sname == "test":
                met["ci95"] = bootstrap_ci(pd.DataFrame({"y": d[ycol].values, "p": p, "student_id": d.student_id.values}),
                                           _risk_light, ["pr_auc", "roc_auc", "brier"], resamples=boots, seed=seed)
                ev["models"][m]["calibration_curve"] = calibration_curve(d[ycol].values, p)
                ev["models"][m]["decision_curve"] = decision_curve(d[ycol].values, p)
            ev["models"][m][sname] = met
        cal_metrics[m] = ev["models"][m].get("calibration", {})
    elig = {m for m in RISK_MODELS if _eligible("risk", m, cal_metrics[m], head)}
    sel, reason, no_skill = _select("risk", cal_metrics, elig)
    ev.update({"selected_model": sel, "selection_reason": reason, "no_skill": no_skill, "eligible_models": sorted(elig), "info": head.info})
    if len(te):
        p_sel = head.predict_proba(te, sel)
        frame = pd.DataFrame({"y": te[ycol].values, "p": p_sel, "student_id": te.student_id.values, "term_id": te[cohort_col].values})
        # every reported test number of the selected model gets a student-cluster bootstrap interval
        ev["models"][sel]["test"]["ci95"] = bootstrap_ci(frame, _risk_full(settings), RISK_CI_KEYS, resamples=boots, seed=seed)
        full = _risk_full(settings)
        ev["test_by_student_history"] = _by_history(
            te.assign(p=p_sel, y=te[ycol].values),
            lambda part: {kk: v for kk, v in full(part.assign(term_id=part[cohort_col])).items()
                          if kk in ("events", "base_rate", "pr_auc", "roc_auc", "brier", "calibration_slope")})
    return ev, sel, head


def _fit_eval_ordinal(G: pd.DataFrame, num, cat, backend, seed, settings: Settings, scale, letter_scale: bool, boots: int, mono: bool):
    tr, cal, _ = _split_frames(G)
    head = OrdinalHead(scale.labels, num, cat, backend, seed, settings.model.letter_min_class_count, letter_scale, monotone=mono).fit(
        tr, tr.y_grade_index.values.astype(int), tr.student_id, cal, cal.y_grade_index.values.astype(int), settings.model.tuning)
    ev, sel = _eval_ordinal(head, G, scale, boots, seed, "argmax")
    return ev, sel, head


def _eval_ordinal(head: OrdinalHead, G: pd.DataFrame, scale, boots: int, seed: int, rule: str) -> tuple[dict, str]:
    """Metrics, eligibility and selection of a fitted grade head, with one grade summary rule for the point predictions
    (QWK, exact and within-one accuracy, confusion matrix). Probabilities and log loss do not depend on the rule."""
    tr, cal, te = _split_frames(G)
    K = len(scale.labels)
    ev: dict = {"kind": "ordinal", "labels": scale.labels, "models": {}}
    cal_metrics = {}
    for m in MODELS:
        ev["models"][m] = {}
        for sname, d in (("train", tr), ("calibration", cal), ("test", te)):
            if not len(d):
                continue
            Pm = head.predict_proba(d, m)
            y = d.y_grade_index.values.astype(int)
            met = ordinal_metrics(y, Pm, rule)
            if sname == "calibration" and m != "B0":
                met["qwk_by_rule"] = {r: ordinal_metrics(y, Pm, r)["qwk"] for r in GRADE_RULES}
            if sname == "test":
                df = pd.DataFrame(Pm, columns=[f"p{j}" for j in range(K)]).assign(y=y, student_id=d.student_id.values)
                met["ci95"] = bootstrap_ci(df, lambda x: _ord_light(x, K, rule), ["qwk", "macro_f1", "within_one", "brier", "log_loss", "accuracy"],
                                           resamples=boots, seed=seed)
                cm = np.zeros((K, K), int)
                np.add.at(cm, (y, summarise_grades(Pm, rule)), 1)
                ev["models"][m]["confusion_matrix"] = cm.tolist()
            ev["models"][m][sname] = met
        cal_metrics[m] = ev["models"][m].get("calibration", {})
    # reference: the baseline grade mix (B0) on the calibration term; learned models must beat its log loss
    ref_ll = cal_metrics["B0"].get("log_loss", np.nan)
    elig = {m for m in MODELS if _eligible("ordinal", m, cal_metrics[m], ref_log_loss=ref_ll)}
    sel, reason, no_skill = _select("ordinal", cal_metrics, elig)
    ev.update({"selected_model": sel, "selection_reason": reason, "no_skill": no_skill, "eligible_models": sorted(elig), "info": head.info,
               "baseline_log_loss_calibration": ref_ll, "eligibility": _ordinal_eligibility_notes(cal_metrics, ref_ll), "grade_rule": rule})
    if len(te):
        Pm = head.predict_proba(te, sel)
        ev["test_by_student_history"] = _by_history(
            te.assign(_i=np.arange(len(te))),
            lambda part: {kk: v for kk, v in ordinal_metrics(part.y_grade_index.values.astype(int), Pm[part._i.values], rule).items()
                          if kk in ("qwk", "macro_f1", "within_one")})
    return ev, sel


def choose_grade_rule(cal_qwk: list[dict[str, float]]) -> tuple[str, dict[str, float]]:
    """One grade summary rule per dataset (H3b): the rule with the highest mean calibration-term QWK over the learned
    grade models (B1, C1) of all checkpoints, kept only if it beats argmax by the selection margin; otherwise argmax."""
    if not cal_qwk:
        return "argmax", {}
    mean = {r: float(np.nanmean([c.get(r, np.nan) for c in cal_qwk])) for r in GRADE_RULES}
    best = max(GRADE_RULES, key=lambda r: -np.inf if not np.isfinite(mean[r]) else mean[r])
    margin = MARGIN["ordinal"][1]
    return (best if best != "argmax" and mean[best] >= mean["argmax"] + margin else "argmax"), mean


def _fit_eval_regression(R: pd.DataFrame, ycol: str, num, cat, backend, seed, settings: Settings, bounds, rule, pts, boots: int, name: str,
                         mono: bool):
    tr, cal, te = _split_frames(R)
    head = RegressionHead(name, num, cat, bounds, settings.model.interval_coverage, backend, seed, rule, pts, monotone=mono).fit(
        tr, tr[ycol].values, tr.student_id, cal, cal[ycol].values, settings.model.tuning)
    ev: dict = {"kind": "regression", "label": ycol, "nominal_coverage": settings.model.interval_coverage, "bounds": list(bounds), "models": {}}
    cal_metrics = {}
    for m in MODELS:
        ev["models"][m] = {}
        for sname, d in (("train", tr), ("calibration", cal), ("test", te)):
            if not len(d):
                continue
            pt, lo, hi = head.predict(d, m)
            met = regression_metrics(d[ycol].values, pt, lo, hi)
            if sname == "test":
                df = pd.DataFrame({"y": d[ycol].values, "pt": pt, "lo": lo, "hi": hi, "student_id": d.student_id.values})
                met["ci95"] = bootstrap_ci(df, _reg_light, ["mae", "rmse", "coverage", "mean_width", "r2"], resamples=boots, seed=seed)
            ev["models"][m][sname] = met
        cal_metrics[m] = ev["models"][m].get("calibration", {})
    null_mae = float(np.mean(np.abs(cal[ycol].values - tr[ycol].mean()))) if len(cal) else np.nan
    ev["calibration_null_mae"] = null_mae
    elig = {m for m in MODELS if _eligible("regression", m, cal_metrics[m], null_mae=null_mae)}
    sel, reason, no_skill = _select("regression", cal_metrics, elig)
    ev.update({"selected_model": sel, "selection_reason": reason, "no_skill": no_skill, "eligible_models": sorted(elig), "info": head.info})
    if len(te):
        pt, lo, hi = head.predict(te, sel)
        ev["test_by_student_history"] = _by_history(
            te.assign(_i=np.arange(len(te))),
            lambda part: {kk: v for kk, v in regression_metrics(part[ycol].values, pt[part._i.values], lo[part._i.values],
                                                                hi[part._i.values]).items() if kk in ("mae", "rmse", "coverage")})
    return ev, sel, head


def _coherence(letter_test: tuple[pd.DataFrame, np.ndarray], scale, bundle: DatasetBundle, tp_test: pd.DataFrame) -> dict:
    """Cross-check the two heads (deck slide 11 notes): expected grade points from the letter-grade probabilities,
    credit-weighted per student-term, against the GPA head's median on the test term. Large disagreements point to
    data or model problems; neither head is adjusted."""
    rows, P = letter_test
    pts = np.array([scale.points[lab] for lab in scale.labels])
    credits = rows.offering_id.map(bundle.tables["offerings"].set_index("offering_id").get("credits", pd.Series(dtype=float))) \
        if "offering_id" in rows.columns else pd.Series(np.nan, index=rows.index)
    d = pd.DataFrame({"student_id": rows.student_id.values, "term_id": rows.term_id.values,
                      "w": pd.to_numeric(credits, errors="coerce").fillna(1.0).values, "ep": P @ pts})
    agg = d.assign(wep=d.w * d.ep).groupby(["student_id", "term_id"])[["wep", "w"]].sum()
    agg["from_letters"] = agg.wep / agg.w
    m = tp_test.set_index(["student_id", "term_id"])[["gpa_pt", "y_term_gpa"]].join(agg[["from_letters"]], how="inner")
    if len(m) < 10:
        return {"n": int(len(m)), "note": "too few student-terms to compare"}
    diff = (m.from_letters - m.gpa_pt).abs()
    return {"n": int(len(m)), "mean_abs_difference": float(diff.mean()), "share_differ_over_0_5": float((diff > 0.5).mean()),
            "correlation": float(np.corrcoef(m.from_letters, m.gpa_pt)[0, 1]),
            "mae_vs_actual_gpa_head": float((m.gpa_pt - m.y_term_gpa).abs().mean()),
            "mae_vs_actual_from_letters": float((m.from_letters - m.y_term_gpa).abs().mean()),
            "description": "Expected grade points from the letter-grade head (all enrolled courses, credit-weighted) vs the GPA head's "
                           "median, test term. The letter head includes courses later withdrawn, the GPA excludes them."}


def _course_transfer(E: pd.DataFrame, num, cat, backend, seed, head: RiskHead, mono: bool) -> dict:
    """Course-transfer check: retrain C1 (same tuned settings and constraints) without one group of courses and score that
    group's test rows. 'with course history' keeps earlier-term statistics of the held-out courses (a course new to the model
    but not to the institution); 'no course history' also removes them (a brand-new course)."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    groups = course_holdout_groups(E.course_id.unique().tolist(), 2)
    params = head.info.get("gbdt_params")
    rows = []
    for g in (0, 1):
        held = {c for c, gg in groups.items() if gg == g}
        tr = E[(E.split == "train") & ~E.course_id.isin(held)]
        te = E[(E.split == "test") & E.course_id.isin(held)]
        if len(te) < 50 or te.y_event_fw.nunique() < 2 or tr.y_event_fw.nunique() < 2:
            continue
        res = {"held_out_courses": sorted(held), "n_test": int(len(te))}
        y = te.y_event_fw.values
        for label, feats in (("unseen_course", num), ("unseen_course_no_history", [f for f in num if not f.startswith("course_hist")])):
            prep = TabularPrep(feats, [c for c in cat if c != "course_id"]).fit(tr)
            Xtr = prep.tree(tr)
            mv = monotone_vector(list(Xtr.columns), outcome_is_risk=True) if mono else None
            m = make_gbdt("binary", backend, seed, params, balanced=True, monotone=mv).fit(Xtr, tr.y_event_fw.values.astype(int))
            p_out = m.predict_proba(prep.tree(te))[:, 1]
            res[f"{label}_pr_auc"] = float(average_precision_score(y, p_out))
            res[f"{label}_roc_auc"] = float(roc_auc_score(y, p_out))
        p_in = head.raw(te, "C1")
        res["seen_course_pr_auc"] = float(average_precision_score(y, p_in))
        res["seen_course_roc_auc"] = float(roc_auc_score(y, p_in))
        rows.append(res)
    return {"description": "C1 retrained without the held-out courses (same tuned settings; course_id not used), scored on those courses' "
                           "test-term rows, vs the C1 model that saw them; before calibration. 'No history' also drops earlier-term "
                           "statistics of the held-out courses, as for a brand-new course.",
            "results": rows}
