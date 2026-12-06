"""Generate a Markdown model card from manifest.json + evaluation.json (sections follow an abridged TRIPOD+AI layout)."""

from __future__ import annotations

import json
from pathlib import Path

HEAD_TITLES = {"risk_fw": "At-risk (fail or withdrawal after the checkpoint)", "risk_gpa": "At-risk (term GPA below threshold)",
               "letter": "Letter grade / ordinal outcome", "term_gpa": "Term GPA", "score_proxy": "Coursework score proxy"}
KEY_METRIC = {"risk": ["pr_auc", "roc_auc", "brier", "calibration_slope", "precision_at_capacity", "recall_at_capacity"],
              "ordinal": ["qwk", "macro_f1", "within_one", "brier"], "regression": ["mae", "rmse", "coverage", "mean_width"]}


def _fmt(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def _range(rows: list[dict], key: str) -> str:
    v = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
    return f"{min(v):.3f}-{max(v):.3f}" if v else "n/a"


def _ci(ci: dict, key: str) -> str:
    c = ci.get(key)
    return f" [{_fmt(c[0])}, {_fmt(c[1])}]" if c else ""


def write_model_card(art: Path) -> Path:
    man = json.loads((art / "manifest.json").read_text(encoding="utf-8"))
    ev = json.loads((art / "evaluation.json").read_text(encoding="utf-8"))
    L = []
    synth = man["is_synthetic"]
    L.append(f"# Model card: {man['dataset_id']} ({man['artifact_version']})\n")
    if synth:
        L.append("> **SYNTHETIC SAMPLE DATA.** These models were trained on generated records. The metrics below demonstrate "
                 "that the pipeline runs; they are **not** evidence of real-world performance. Synthetic grades and GPAs are computed "
                 "from the same simulated marks the features use, so grade and GPA metrics here are partly circular.\n")
    elif man["mode"] == "public":
        L.append("> **PUBLIC-DATA DEMONSTRATION.** Trained on a public dataset whose outcomes are not AURAK GPA or letter grades. "
                 "Results do not establish how a model would perform on AURAK students.\n")
    if man.get("test_term_note"):
        L.append(f"> **{man.get('test_term_status', '').upper()} TEST.** {man['test_term_note']}\n")
    L.append("## 1. Intended use (TRIPOD+AI: title, objectives)\nAdvisory early-warning support at fixed term checkpoints. Every flag "
             "must be reviewed by a human advisor before any outreach. Not for admission, grading, discipline or any automated decision.\n")
    L.append("## 2. Data source and participants\n")
    L.append(f"- Dataset: {man['dataset_id']} ({man['dataset_version']}); mode: {man['mode']}")
    L.append(f"- Provenance: {man['provenance']}")
    L.append(f"- Licence: {man['licence']}")
    L.append(f"- Split (term-forward): {man['split']['description']}. Students may appear in more than one term; their earlier-term "
             "records are past information. Test results are also reported separately for new and returning students.")
    for n in man.get("notes", []):
        L.append(f"- Note: {n}")
    L.append("\n## 3. Outcomes\n")
    L.append("| Target | Support | Definition / reason |\n|---|---|---|")
    for t, s in man["targets"].items():
        L.append(f"| {t} | {s['kind'] if s['supported'] else 'not supported'} | {s['definition'] or s['reason']} |")
    L.append(f"\nRisk event at training: {man['label_definitions']['risk_fw']}")
    cal = man["calendar"]
    L.append(f"\n## 4. Predictors and timing\nCheckpoints: weeks {cal['checkpoints']}; cut-off = end of week k (day 7k-1), but never "
             "inside an offering's final-exam period (features stop the day before it). Coursework scores count only once released "
             f"(release lags by assessment kind: {man.get('score_release_lag_days') or 'none'}). Withdrawal deadline setting: week "
             f"{cal['withdrawal_deadline_week']} ({cal['withdrawal_deadline_status']}). Dataset note: {man.get('dataset_calendar_note', '')}\n")
    L.append("Protected attributes are used only for the subgroup audit, never as inputs. Missing values: trees use them natively; "
             "linear models use training medians plus missing-value indicators.\n")
    L.append("## 5. Analysis\n")
    L.append(f"- Ladder per checkpoint and head: B0 explicit baseline, B1 interpretable model, C1 gradient boosting ({man['gbdt_backend']}"
             f"{', with monotone constraints' if man.get('monotone_constraints') else ''}). Selection on the calibration term only. A model "
             "qualifies only if it shows skill there (risk: ROC-AUC above 0.5, PR-AUC above the base rate and an accepted calibrator; "
             "grades: QWK above 0; regression: lower MAE than the training mean). Among qualifying models C1 must beat the simpler ones by "
             "a margin, then B1 must beat B0. Risk heads then try E1 (average of the calibrated B1 and C1 probabilities) and E2 (average of the "
             "calibrated B1, C1 and a random forest); each replaces the current choice only if it beats it by the margin. If none qualifies, B0 is kept, flagged 'no demonstrated skill', and individual predictions are withheld.")
    L.append("- Feature sets: from week 1, each head is also fitted with richer weekly features (click patterns, days since last activity, "
             "late submissions, standing among classmates). They are kept only if they beat the standard features by the same margin "
             "on the calibration term.")
    L.append("- Intervals: split-conformal (B0/B1) or conformalized quantile regression (C1) on the calibration term.")
    L.append("- Risk probabilities: class weights in training, then Platt/isotonic recalibration on the calibration term. "
             "Isotonic needs at least 10 distinct levels (else Platt); Platt needs a positive slope (else left uncalibrated).")
    gr = man.get("grade_summary_rule") or {}
    if gr:
        means = ", ".join(f"{r} {v:.3f}" for r, v in (gr.get("calibration_mean_qwk") or {}).items())
        L.append(f"- Predicted grade (one grade from the probabilities): **{gr.get('rule', 'argmax')}**, chosen once for the dataset on the "
                 f"calibration term (mean calibration QWK of B1 and C1: {means}); a rule other than argmax is used only if it beats argmax by "
                 "the margin. QWK, exact and within-one accuracy, the confusion matrix and grade model selection use this rule.")
    L.append("- Grade probabilities (B1, C1): temperature scaling on the calibration term (one parameter, fitted on log loss). "
             "A learned grade model qualifies only if its QWK is above 0 and its calibrated log loss beats the baseline grade mix (B0).")
    L.append("- 95% intervals: student-cluster bootstrap on the test term; the selected risk model has intervals for every reported metric. "
             "Capacity metrics apply the advisor capacity within each term, as the dashboard does.\n")
    L.append("## 6. Results on the held-out test term (per checkpoint)\n")
    for k, ck in ev["checkpoints"].items():
        L.append(f"### Week {k} (cut-off day {ck['cutoff_day']}; population {ck['population']})\n")
        if ck.get("late_withdrawals_unlabelled"):
            L.append(f"{ck['late_withdrawals_unlabelled']} withdrawal(s) recorded after the declared deadline were left unlabelled.\n")
        for h, reason in ck.get("skipped_heads", {}).items():
            L.append(f"**{HEAD_TITLES.get(h, h)}** - not trained at this checkpoint: {reason}\n")
        for h, he in ck["heads"].items():
            keys = KEY_METRIC[he["kind"]]
            flag = " **No demonstrated skill: individual predictions withheld.**" if he.get("no_skill") else ""
            L.append(f"**{HEAD_TITLES.get(h, h)}** - selected **{he['selected_model']}**: {he['selection_reason']}{flag}\n")
            if he.get("feature_choice"):
                L.append(f"Features: {he['feature_choice']}\n")
            L.append("| Model | n | " + " | ".join(keys) + " |\n|---|---|" + "---|" * len(keys))
            for m, mm in he["models"].items():
                t = mm.get("test", {})
                L.append(f"| {m} | {t.get('n', 'n/a')} | " + " | ".join(_fmt(t.get(x)) for x in keys) + " |")
            ci = he["models"][he["selected_model"]].get("test", {}).get("ci95", {})
            if ci:
                L.append("\n95% intervals for the selected model: " + "; ".join(f"{x}{_ci(ci, x)}" for x in ci))
            hist = he.get("test_by_student_history")
            if hist:
                parts = []
                for grp, v in hist.items():
                    if "note" in v:
                        parts.append(f"{grp.replace('_', ' ')}: n={v['n']} ({v['note']})")
                    else:
                        parts.append(f"{grp.replace('_', ' ')}: n={v['n']}, " + ", ".join(f"{a} {_fmt(b)}" for a, b in v.items() if a not in ("n", "students")))
                L.append("\nNew vs returning students (selected model, test term): " + "; ".join(parts))
            checks = he.get("info", {}).get("calibration_checks")
            if checks:
                L.append("\nCalibration checks: " + "; ".join(f"{m}: {c}" for m, c in checks.items()))
            if he.get("eligibility"):
                L.append("\nQualification on the calibration term: " + "; ".join(f"{m} {c}" for m, c in he["eligibility"].items()))
            L.append("")
        coh = ck.get("coherence")
        if coh and "mean_abs_difference" in coh:
            L.append(f"**Letter/GPA coherence, week {k}:** expected grade points from the letter head vs the GPA head on {coh['n']} test "
                     f"student-terms: mean absolute difference {_fmt(coh['mean_abs_difference'])}, {coh['share_differ_over_0_5']:.0%} differ by "
                     f"more than 0.5, correlation {_fmt(coh['correlation'])}.\n")
        risk = ck["heads"].get("risk_fw", {})
        fa = risk.get("fairness")
        if fa and fa.get("attributes"):
            L.append(f"**Subgroup audit, week {k}** (audit only; Elevated cut-off {_fmt(fa['threshold'])}; High tier = capacity-limited list)\n")
            L.append("| Attribute | Groups reported | Suppressed | Recall at cut-off (min-max) | Recall in High tier (min-max) "
                     "| Max abs calibration gap | Max ABROCA |\n|---|---|---|---|---|---|---|")
            for attr, a in fa["attributes"].items():
                g = a.get("groups", [])
                if not g:
                    L.append(f"| {attr} | 0 | {len(a.get('suppressed', []))} | n/a | n/a | n/a | n/a |")
                    continue
                gap = max(abs(r.get("calibration_in_the_large", 0.0)) for r in g)
                ab = max((r.get("abroca_vs_rest") or 0.0) for r in g)
                L.append(f"| {attr} | {len(g)} | {len(a.get('suppressed', []))} | {_range(g, 'recall_at_threshold')} | "
                         f"{_range(g, 'recall_high_tier')} | {gap:.3f} | {ab:.3f} |")
            L.append("")
        ct = risk.get("course_transfer")
        if ct and ct.get("results"):
            L.append(f"**Course-transfer check, week {k}**: {ct['description']}\n")
            for r in ct["results"]:
                L.append(f"- {len(r['held_out_courses'])} held-out courses, n={r['n_test']}: PR-AUC unseen {_fmt(r.get('unseen_course_pr_auc'))}, "
                         f"unseen and no course history {_fmt(r.get('unseen_course_no_history_pr_auc'))}, seen {_fmt(r.get('seen_course_pr_auc'))}; "
                         f"ROC-AUC unseen {_fmt(r.get('unseen_course_roc_auc'))}, no history {_fmt(r.get('unseen_course_no_history_roc_auc'))}, "
                         f"seen {_fmt(r.get('seen_course_roc_auc'))}")
            L.append("")
    L.append("## 7. Limitations\n")
    L.append("- Public datasets differ from AURAK in population, delivery mode, grading and calendar; no AURAK data were used.")
    L.append("- GPA and letter-grade performance for AURAK can only be established with authorised AURAK records. The GPA head has "
             "no real-data validation; the letter-grade and mark heads were tested on real Universiti Malaya grades (SED, LMS data "
             "only), where the letter-grade head was weak (kappa 0.08-0.25) and only modestly better than the grade mix in log loss.")
    L.append("- Explanations describe the model's behaviour, not causes; correlations are not interventions.")
    L.append("- Thresholds, tiers and capacity defaults are provisional until set by the advising team.")
    L.append("- Score release lags are assumptions where the data have no release dates.")
    path = art / "MODEL_CARD.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
