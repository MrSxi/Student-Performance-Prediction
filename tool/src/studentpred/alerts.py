"""Explanations for results that look wrong at first sight. The dashboard shows them in bold where the result appears.

An alert is raised when a measure gets worse from one checkpoint to the next, although more evidence is available later in
the term. The explanation names the cause it can detect:
* a different model or feature set was selected at that week;
* the outcome being predicted changed (the withdrawal period closed);
* the rows being measured changed;
* otherwise, normal variation.

It also names measures that improved over the same weeks, so a reader sees the trade-off rather than a bare drop.
"""

from __future__ import annotations

from typing import Any

# (metric key, direction, tolerance, plain label); direction "toward" means closer to the nominal value is better
MEASURES = {
    "risk": [("roc_auc", "higher", 0.01, "ranking (ROC-AUC)"), ("pr_auc", "higher", 0.01, "list quality (PR-AUC)"),
             ("brier", "lower", 0.005, "probability error (Brier)")],
    "ordinal": [("qwk", "higher", 0.01, "grade agreement (kappa)"), ("accuracy", "higher", 0.02, "exact grade right"),
                ("within_one", "higher", 0.02, "within one grade"), ("log_loss", "lower", 0.02, "probability error (log loss)")],
    "regression": [("mae", "lower_rel", 0.03, "average miss (MAE)"), ("coverage", "toward", 0.03, "share inside the range")],
}
SELECTION_MEASURE = {"risk": "list quality (PR-AUC)", "ordinal": "grade agreement (kappa)", "regression": "average miss (MAE)"}
HEAD_KIND = {"risk_fw": "risk", "risk_gpa": "risk", "letter": "ordinal", "score_proxy": "regression", "term_gpa": "regression"}
GROUP_HEAD = {"risk": "risk_fw", "grades": "letter", "marks": "score_proxy", "gpa": "term_gpa"}
RULE_PHRASE = {"median": "the median grade", "expected": "the probability-weighted average grade"}


def worse(a: float, b: float, direction: str, tol: float, nominal: float | None = None) -> bool:
    if direction == "higher":
        return b < a - tol
    if direction == "lower":
        return b > a + tol
    if direction == "lower_rel":
        return b > a * (1 + tol)
    return nominal is not None and abs(b - nominal) > abs(a - nominal) + tol  # "toward"


def better(a: float, b: float, direction: str, tol: float, nominal: float | None = None) -> bool:
    if direction == "toward":
        return nominal is not None and abs(b - nominal) < abs(a - nominal) - tol
    return worse(b, a, direction, tol, nominal)


def _head(svc: Any, head: str, k: int) -> dict:
    return svc.evaluation.get("checkpoints", {}).get(str(k), {}).get("heads", {}).get(head) or {}


def causes(svc: Any, head: str, k: int, kp: int, n: int | None = None, n_prev: int | None = None, metric: str | None = None) -> list[str]:
    """Plain reasons a measure can differ between weeks kp and k."""
    out = []
    now, prev = _head(svc, head, k), _head(svc, head, kp)
    kind = HEAD_KIND.get(head, "risk")
    if now.get("selected_model") and prev.get("selected_model") and now["selected_model"] != prev["selected_model"]:
        out.append(f"A different model is used from week {k} ({prev['selected_model']} at week {kp}, {now['selected_model']} now). "
                   f"Models are chosen on {SELECTION_MEASURE[kind]} before the held-out test data are seen, and the newly chosen one "
                   "did better on that measure, which does not guarantee that every other measure improves.")
    elif now.get("feature_set") and prev.get("feature_set") and now["feature_set"] != prev["feature_set"]:
        out.append(f"The same model type is used, but with a different set of inputs ({prev['feature_set']} at week {kp}, "
                   f"{now['feature_set']} now), chosen on the calibration term.")
    if head in ("risk_fw",) and hasattr(svc, "event_definition") and svc.event_definition(k) != svc.event_definition(kp):
        out.append(f"The outcome itself changes at week {k}: {svc.event_definition(k)} The numbers are therefore not directly comparable.")
    if n is not None and n_prev and abs(n - n_prev) / n_prev > 0.10:
        out.append(f"The rows measured changed ({n_prev:,} at week {kp}, {n:,} now), for example because students withdrew.")
    if metric == "accuracy" and kind == "ordinal" and getattr(svc, "grade_rule", "argmax") in RULE_PHRASE:
        out.append(f"For this dataset the predicted grade is {RULE_PHRASE[svc.grade_rule]}, which lands closer to the real grade on "
                   "average but is exactly right less often, and is sensitive to which model is used.")
    if not out:
        if n is not None and n >= 2000:
            out.append(f"The same model and inputs were used at both weeks. With {n:,} rows this is unlikely to be chance: the "
                       "held-out students behave differently from those the model and its ranges were tuned on, more so at this week.")
        else:
            out.append("The same model and inputs were used at both weeks, so this is most likely normal variation for a selection "
                       "of this size, not a fault.")
    return out


def compare(vals_now: dict, vals_prev: dict, kind: str, label_of: dict | None = None, nominal: float | None = None) -> tuple[list, list]:
    """(worse, better) lists of (key, plain label, previous, now) for one output."""
    w, b = [], []
    for key, direction, tol, plain in MEASURES[kind]:
        a, c = vals_prev.get(key), vals_now.get(key)
        if a is None or c is None:
            continue
        lab = (label_of or {}).get(key, plain)
        if worse(a, c, direction, tol, nominal):
            w.append((key, lab, a, c))
        elif better(a, c, direction, tol, nominal):
            b.append((key, lab, a, c))
    return w, b


def _fmt(key: str, v: float) -> str:
    return f"{v:.0%}" if key in ("accuracy", "within_one", "coverage") else f"{v:.2f}" if key == "mae" else f"{v:.3f}"


def below_commonest(svc: Any, accuracy: float | None, confusion: list | None) -> dict | None:
    """Exact hits below what always guessing the commonest real grade would get (from the test confusion matrix)."""
    if accuracy is None or not confusion:
        return None
    rows = [sum(r) for r in confusion]
    total = sum(rows)
    if not total:
        return None
    common = max(rows) / total
    if accuracy >= common - 0.005:
        return None
    rule = getattr(svc, "grade_rule", "argmax")
    how = (f"The predicted grade is {RULE_PHRASE[rule]}, which lands closer to the real grade on average but is exactly right less "
           "often. " if rule in RULE_PHRASE else "")
    return {"metric": "accuracy_vs_commonest", "headline": f"Exact hits ({accuracy:.0%}) are below always guessing the commonest grade "
                                                           f"({common:.0%}).",
            "detail": how + f"With {len(confusion)} possible grades, exact hits are a harsh measure: judge the grade predictions by grade "
                            "agreement (kappa) and within-one hits instead."}


def build(svc: Any, head: str, k: int, kp: int, vals_now: dict, vals_prev: dict, n: int | None = None, n_prev: int | None = None,
          nominal: float | None = None, label_of: dict | None = None) -> list[dict]:
    kind = HEAD_KIND.get(head, "risk")
    worse_list, better_list = compare(vals_now, vals_prev, kind, label_of, nominal)
    alerts = []
    for key, lab, a, c in worse_list:
        detail = causes(svc, head, k, kp, n, n_prev, key)
        gains = [f"{bl} went from {_fmt(bk, ba)} to {_fmt(bk, bc)}" for bk, bl, ba, bc in better_list]
        if gains:
            detail.append(f"Over the same weeks, {'; '.join(gains)}, so this is a trade-off rather than a general loss.")
        verb = "moved further from the target" if key == "coverage" else "got worse"
        alerts.append({"metric": key, "headline": f"{lab[0].upper() + lab[1:]} {verb} from week {kp} to week {k}: "
                                                   f"{_fmt(key, a)} then, {_fmt(key, c)} now.", "detail": " ".join(detail)})
    return alerts


def evaluation_alerts(svc: Any) -> dict:
    """Alerts for the Model quality page: the selected model's held-out test results, week by week, for every output."""
    ev = svc.evaluation.get("checkpoints", {})
    ks = sorted(int(k) for k in ev)
    nominal = svc.settings.model.interval_coverage
    out: dict = {}
    no_history: dict[int, float] = {}
    if hasattr(svc, "stored"):
        preds = svc.stored()[0]
        test_rows = preds[preds.split == "test"]
        no_history = {int(k): float(g.insufficient_history.astype(bool).mean()) for k, g in test_rows.groupby("checkpoint")}
    for i, k in enumerate(ks):
        for head, h in ev[str(k)].get("heads", {}).items():
            kind = HEAD_KIND.get(head)
            if not kind or h.get("no_skill"):
                continue
            test = h.get("models", {}).get(h.get("selected_model"), {}).get("test", {}) or {}
            alerts = []
            share = no_history.get(k, 0.0)
            if share >= 0.5 and head in ("risk_fw", "letter"):
                alerts.append({"metric": "no_history", "headline": f"At week {k}, {share:.0%} of the test students have no individual "
                                                                    "history, so nobody is shown this model's prediction.",
                               "detail": "The dashboard and the student reports show these students the course's usual rate instead "
                                         "(a labelled baseline). The numbers on this page describe how well the model would rank "
                                         "students using course-level information only."})
            if i > 0:
                ph = ev[str(ks[i - 1])].get("heads", {}).get(head)
                if ph and not ph.get("no_skill"):
                    ptest = ph.get("models", {}).get(ph.get("selected_model"), {}).get("test", {}) or {}
                    alerts += build(svc, head, k, ks[i - 1], test, ptest, test.get("n"), ptest.get("n"), nominal)
            if kind == "ordinal":
                low = below_commonest(svc, test.get("accuracy"), h.get("models", {}).get(h.get("selected_model"), {}).get("confusion_matrix"))
                if low:
                    alerts.append(low)
            slope = test.get("calibration_slope")
            if kind == "risk" and slope is not None and abs(slope - 1) > 0.3:
                alerts.append({"metric": "calibration_slope", "headline": f"Calibration slope {slope:.2f} on the test term (1 is ideal).",
                               "detail": ("The predicted chances are too spread out: high ones too high and low ones too low. " if slope < 1 else
                                          "The predicted chances are too squeezed together: the riskiest students are riskier than shown. ")
                                         + "This usually means the test term differs from the term used to calibrate (for example a new "
                                         "cohort, online teaching, or different courses). The ranking can still be good."})
            if alerts:
                out.setdefault(str(k), {})[head] = alerts
    return out
