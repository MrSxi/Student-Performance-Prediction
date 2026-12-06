"""Aggregations for the dashboard, computed from the active artifact's stored calibration/test-term
predictions (a retrospective demonstration of what the tool would have shown at each checkpoint)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import advice
from .metrics import summarise_grades
from .selection_metrics import add_week_alerts, selection_metrics
from .service import TIER_ELEVATED, TIER_HIGH, TIER_LOWER, PredictionService, assign_tiers

EVIDENCE_COLS = ["prior_cgpa", "prior_fail_rate", "admission_score", "course_hist_event_rate", "cw_frac_assessed", "cw_n_due",
                 "cw_n_missing", "cw_score_mean", "cw_score_on_due", "att_rate", "att_rate_last2w", "lms_total", "lms_last2w",
                 "lms_active_week_frac", "lms_trend", "prior_attempts", "highest_education_level", "registration_day"]


def _tiers_for(preds: pd.DataFrame, svc: PredictionService) -> pd.Series:
    """Tiers are assigned within each (checkpoint, term) advising cohort, then filtered for display."""
    out = pd.Series("", index=preds.index, dtype=object)
    if "risk_fw_p" not in preds.columns:
        return out
    ok = ~preds.insufficient_history.astype(bool) & preds.risk_fw_p.notna()
    for (k, _), g in preds[ok].groupby(["checkpoint", "term_id"]):
        if svc.no_skill("risk_fw", int(k)):
            continue  # no individual risk at a checkpoint where no model showed skill
        tiers, _ = assign_tiers(g.risk_fw_p.values, svc.settings, svc.usual_rate(int(k)))
        out.loc[g.index] = tiers
    return out


def _tier_notes(counts: dict, n: int, svc: PredictionService, k: int, ok: pd.DataFrame) -> list[dict]:
    """Plain explanations for tier results that would otherwise look wrong (shown in bold on the Class view)."""
    notes: list[dict] = []
    if not n:
        return notes
    cut, thr, usual = svc.elevated_cutoff(k), svc.settings.risk.elevated_threshold, svc.usual_rate(k)
    flagged = counts[TIER_HIGH] + counts[TIER_ELEVATED]
    pmax = float(ok.risk_fw_p.max())
    if usual is None:
        usual = float(ok.risk_fw_p.mean())
    if cut < thr and usual is not None:
        notes.append({"headline": f"Elevated starts at {cut:.1%} here, not at the configured {thr:.0%}.",
                      "detail": f"The outcome is rare in this dataset: the usual rate in the training terms is {usual:.1%}, and the highest "
                                f"predicted chance this week is {pmax:.1%}. A fixed {thr:.0%} cut-off would flag almost nobody, so for rare "
                                f"outcomes Elevated begins at {svc.settings.risk.elevated_relative_multiplier:g} times the usual rate. "
                                "Change this in Settings (Risk tiers)."})
    if flagged == 0:
        notes.append({"headline": "Nobody is flagged at this week.",
                      "detail": f"The highest predicted chance is {pmax:.1%}, below the Elevated cut-off of {cut:.1%}."})
    elif flagged / n > 0.6:
        notes.append({"headline": f"Most students ({flagged / n:.0%}) are Elevated or High at this week.",
                      "detail": f"The outcome is common in this dataset (the usual rate is {usual:.0%}), so a {cut:.0%} chance is "
                                f"{'below' if usual is not None and usual > cut else 'close to'} the typical student's. Elevated is therefore "
                                f"not selective here. Use the High tier (the top {counts[TIER_HIGH]} by risk) as the priority list."})
    return notes


def filters(svc: PredictionService) -> dict:
    preds, _, _ = svc.stored()
    terms = preds.groupby("term_id").split.agg(lambda s: "/".join(sorted(s.unique()))).to_dict()
    return {"terms": [{"term_id": t, "role": r} for t, r in sorted(terms.items())], "courses": sorted(preds.course_id.unique().tolist()),
            "checkpoints": svc.checkpoints, "default_term": _default_term(preds)}


def _default_term(preds: pd.DataFrame) -> str:
    """The latest term with held-out test rows (with a course split, test courses share the term with calibration ones)."""
    test = preds[preds.split == "test"]
    return str((test if len(test) else preds).term_id.max())


def cohort(svc: PredictionService, checkpoint: int, term_id: str | None, course_id: str | None) -> dict:
    preds, tpreds, snaps = svc.stored()
    term_id = term_id or _default_term(preds)
    base = preds[preds.term_id == term_id].copy()
    if not len(base):
        return {"empty": True, "message": f"No stored predictions for term {term_id}."}
    base["tier"] = _tiers_for(base, svc)
    sel = base if not course_id or course_id == "all" else base[base.course_id == course_id]
    cur = sel[sel.checkpoint == checkpoint]
    res: dict = {"checkpoint": checkpoint, "term_id": term_id, "course_id": course_id or "all", "term_role": "/".join(sorted(cur.split.unique())) if len(cur) else "",
                 "denominator": int(len(cur)), "n_students": int(cur.student_id.nunique()),
                 "n_insufficient_history": int(cur.insufficient_history.sum()),
                 "scope_note": svc.validation_scope(), "capacity_rule": svc.settings.risk.model_dump()}
    if not len(cur):
        res["empty"] = True
        return res
    sn = snaps[(snaps.checkpoint == checkpoint) & snaps.enrollment_id.isin(set(cur.enrollment_id))]
    # datasets without coursework records (KU Leuven, SED) must not report every enrolment as "no coursework due yet"
    has_cw = bool("cw_n_due" in snaps.columns and (snaps.cw_n_due.fillna(0) > 0).any())
    res["missing_data"] = {
        "coursework_recorded": has_cw,
        "no_coursework_due_yet": int((sn.cw_n_due.fillna(0) == 0).sum()) if has_cw else None,
        "no_lms_activity": int((sn.lms_total.fillna(0) == 0).sum()) if "lms_total" in sn.columns and sn.lms_total.notna().any() else None,
        "lms_not_used_at_this_checkpoint": bool("lms_total" not in sn.columns or sn.lms_total.isna().all()),
        "insufficient_history": int(cur.insufficient_history.sum())}
    sup = svc.target_support()
    if svc.no_skill("risk_fw", checkpoint):
        res["risk"] = {"unsupported": True, "reason": f"No model ranked students better than chance on the calibration term at week "
                                                      f"{checkpoint}, so individual risk and tiers are withheld at this checkpoint."}
    elif "risk_fw_p" in cur.columns and cur.risk_fw_p.notna().any() and sup["risk_fw"]["enabled"]:
        ok = cur[~cur.insufficient_history.astype(bool)]
        counts = {t: int((ok.tier == t).sum()) for t in (TIER_HIGH, TIER_ELEVATED, TIER_LOWER)}
        hist = np.histogram(ok.risk_fw_p, bins=np.linspace(0, 1, 11))[0].tolist()
        usual = svc.usual_rate(checkpoint)
        res["risk"] = {"event_definition": svc.event_definition(checkpoint), "kind": sup["risk_fw"]["kind"], "tier_counts": counts,
                       "n_scored": int(len(ok)), "mean_probability": float(ok.risk_fw_p.mean()) if len(ok) else None,
                       "histogram": {"bins": np.round(np.linspace(0, 1, 11), 2).tolist(), "counts": hist},
                       "elevated_threshold": svc.elevated_cutoff(checkpoint),
                       "elevated_threshold_configured": svc.settings.risk.elevated_threshold,
                       "usual_rate": usual, "relative_multiplier": svc.settings.risk.elevated_relative_multiplier,
                       "max_probability": float(ok.risk_fw_p.max()) if len(ok) else None,
                       "tier_notes": _tier_notes(counts, len(ok), svc, checkpoint, ok),
                       "capacity": svc.settings.risk.capacity_for(int((preds[(preds.term_id == term_id) & (preds.checkpoint == checkpoint)].insufficient_history == 0).sum())),
                       "tiers_status": svc.settings.risk.tiers_status,
                       "observed_event_rate_retrospective": float(cur.y_event_fw.mean()),
                       "withdrawal_window": svc.withdrawal_window(checkpoint)}
        hl = ok[ok.tier == TIER_HIGH].sort_values("risk_fw_p", ascending=False).head(50)
        res["review_list"] = [{"student_id": r.student_id, "course_id": r.course_id, "probability": float(r.risk_fw_p), "tier": r.tier}
                              for r in hl.itertuples()]
    else:
        res["risk"] = {"unsupported": True, "reason": sup["risk_fw"]["reason"] or f"No risk model at week {checkpoint}."}
    lab_cols = [c for c in cur.columns if c.startswith("letter_p_")]
    if svc.no_skill("letter", checkpoint):
        res["grades"] = {"unsupported": True, "reason": f"No grade model beat chance on the calibration term at week {checkpoint}; "
                                                        "predicted grade mixes are withheld."}
    elif lab_cols and cur[lab_cols].notna().all(axis=1).any() and sup["letter"]["enabled"]:
        P = cur[lab_cols].dropna().values
        labels = svc.labels
        res["grades"] = {"labels": labels, "kind": sup["letter"]["kind"], "definition": sup["letter"]["definition"],
                         "expected_counts": P.sum(0).round(1).tolist(),
                         "most_likely_counts": np.bincount(P.argmax(1), minlength=len(labels)).tolist(),
                         "predicted_counts": np.bincount(summarise_grades(P, svc.grade_rule), minlength=len(labels)).tolist(),
                         "grade_rule": svc.grade_rule,
                         "observed_counts_retrospective": np.bincount(cur.y_grade_index.dropna().astype(int), minlength=len(labels)).tolist(),
                         "n_graded_retrospective": int(cur.y_grade_index.notna().sum())}
    else:
        res["grades"] = {"unsupported": True, "reason": sup["letter"]["reason"] or f"No grade model at week {checkpoint}."}
    if "score_proxy_pt" in cur.columns:
        res["score_proxy"] = {"definition": sup["score_proxy"]["definition"], "kind": sup["score_proxy"]["kind"], "mean_predicted": float(cur.score_proxy_pt.mean()),
                              "mean_interval_width": float((cur.score_proxy_hi - cur.score_proxy_lo).mean()),
                              "histogram": np.histogram(cur.score_proxy_pt, bins=np.linspace(0, 100, 11))[0].tolist()}
    tp = None
    if tpreds is not None and sup["term_gpa"]["enabled"]:
        tp = tpreds[(tpreds.term_id == term_id) & (tpreds.checkpoint == checkpoint)]
        if course_id and course_id != "all":
            tp = tp[tp.student_id.isin(set(cur.student_id))]
        res["gpa"] = {"n": int(len(tp)), "median_predicted": float(tp.gpa_pt.median()) if len(tp) else None,
                      "mean_interval_width": float((tp.gpa_hi - tp.gpa_lo).mean()) if len(tp) else None,
                      "histogram": {"bins": np.arange(0, 4.5, 0.5).tolist(), "counts": np.histogram(tp.gpa_pt, bins=np.arange(0, 4.5, 0.5))[0].tolist()},
                      "n_below_threshold_risk_elevated": int((tp.get("risk_gpa_p", pd.Series(dtype=float)) >= svc.settings.risk.elevated_threshold).sum()),
                      "threshold": svc.settings.risk.gpa_threshold, "nominal_coverage": svc.settings.model.interval_coverage}
    else:
        res["gpa"] = {"unsupported": True, "reason": sup["term_gpa"]["reason"]}
    trend = []
    for k in svc.checkpoints:
        g = sel[sel.checkpoint == k]
        ok = g[~g.insufficient_history.astype(bool)]
        ns = svc.no_skill("risk_fw", k)
        trend.append({"checkpoint": k, "denominator": int(len(g)), "n_high": None if ns else int((ok.tier == TIER_HIGH).sum()),
                      "n_elevated": None if ns else int((ok.tier == TIER_ELEVATED).sum()),
                      "mean_probability": float(ok.risk_fw_p.mean()) if len(ok) and "risk_fw_p" in ok.columns and not ns else None,
                      "observed_event_rate_retrospective": float(g.y_event_fw.mean()) if len(g) else None})
    res["trend"] = trend
    res["accuracy"] = selection_metrics(cur, tp, svc, checkpoint)
    # results that get worse from the previous week, for the same selection, are explained in bold (alerts.py)
    ks = svc.checkpoints
    if checkpoint in ks and ks.index(checkpoint) > 0:
        kp = ks[ks.index(checkpoint) - 1]
        prev = sel[sel.checkpoint == kp]
        tpp = None
        if tp is not None and tpreds is not None:
            tpp = tpreds[(tpreds.term_id == term_id) & (tpreds.checkpoint == kp)]
            if course_id and course_id != "all":
                tpp = tpp[tpp.student_id.isin(set(prev.student_id))]
        if len(prev):
            add_week_alerts(res["accuracy"], selection_metrics(prev, tpp, svc, kp), svc, checkpoint, kp)
    return res


def search_students(svc: PredictionService, query: str, term_id: str | None, limit: int = 25) -> list[str]:
    preds, _, _ = svc.stored()
    p = preds if not term_id else preds[preds.term_id == term_id]
    ids = pd.Series(p.student_id.unique())
    q = (query or "").strip()
    if q:
        ids = ids[ids.str.contains(q, regex=False)]
    return sorted(ids.tolist())[:limit]


def student_detail(svc: PredictionService, student_id: str, term_id: str | None) -> dict:
    preds, tpreds, snaps = svc.stored()
    mine = preds[preds.student_id == student_id]
    if term_id:
        mine = mine[mine.term_id == term_id]
    if not len(mine):
        return {"found": False}
    term_id = term_id or mine.term_id.max()
    mine = mine[mine.term_id == term_id]
    cohort_rows = preds[preds.term_id == term_id].copy()
    cohort_rows["tier"] = _tiers_for(cohort_rows, svc)
    tiers = cohort_rows.set_index(["enrollment_id", "checkpoint"]).tier
    courses = []
    for eid, g in mine.groupby("enrollment_id"):
        s = snaps[snaps.enrollment_id == eid].sort_values("checkpoint")
        traj = []
        for k in sorted(g.checkpoint.unique()):
            row = s[s.checkpoint == k]
            recs = svc.predict(row, int(k), explain=True) if len(row) else []
            rec = recs[0] if recs else None
            if rec and rec["outputs"]["risk_fw"].get("status") == "ok":
                rec["outputs"]["risk_fw"]["tier"] = tiers.get((eid, k), "")
            ev = {c: (None if pd.isna(row[c].iat[0]) else float(row[c].iat[0])) for c in EVIDENCE_COLS if c in row.columns} if len(row) else {}
            # the record at the cut-off, for the plain-language advice (outcome columns are never passed on)
            rec_row = {c: row[c].iat[0] for c in row.columns if not c.startswith("y_")} if len(row) else {}
            later = [c for c in svc.checkpoints if c > k]
            plain = advice.read_prediction(rec, rec_row, int(k), dataset_id=svc.dataset_id,
                                           has_withdrawals=bool(svc.manifest.get("has_withdrawals", True)),
                                           next_checkpoint=later[0] if later else None, withdrawal_open=svc.withdrawal_possible_after(int(k)))
            traj.append({"checkpoint": int(k), "prediction": rec, "evidence": ev, "advice": plain})
        y = g.iloc[0]
        outcome_label = None
        if pd.notna(y.y_grade_index):
            outcome_label = svc.labels[int(y.y_grade_index)]
        courses.append({"enrollment_id": eid, "course_id": y.course_id, "trajectory": traj,
                        "retrospective_outcome": {"note": "Known only after the term; shown for this retrospective demonstration.",
                                                  "event": None if pd.isna(y.y_event_fw) else bool(y.y_event_fw),
                                                  "grade": outcome_label,
                                                  "final_mark": None if pd.isna(y.y_final_mark) else float(y.y_final_mark)}})
    gpa = []
    if tpreds is not None:
        t = tpreds[(tpreds.student_id == student_id) & (tpreds.term_id == term_id)].sort_values("checkpoint")
        for r in t.itertuples():
            gpa.append({"checkpoint": int(r.checkpoint), "value": float(r.gpa_pt), "interval": [float(r.gpa_lo), float(r.gpa_hi)],
                        "risk_gpa_probability": float(r.risk_gpa_p) if hasattr(r, "risk_gpa_p") else None,
                        "insufficient_history": bool(r.insufficient_history)})
        actual = t.y_term_gpa.dropna()
    else:
        actual = pd.Series(dtype=float)
    return {"found": True, "student_id": student_id, "term_id": term_id, "courses": courses, "term_gpa": gpa,
            "term_gpa_supported": svc.target_support()["term_gpa"]["enabled"],
            "retrospective_term_gpa": float(actual.iat[0]) if len(actual) else None,
            "scope_note": svc.validation_scope()}
