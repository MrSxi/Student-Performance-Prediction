"""How accurate the stored predictions were for one Class view selection (week x term x course), with short
plain-language comments. Retrospective: outcomes are known only after the term."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import binary_metrics, ordinal_metrics, regression_metrics, summarise_grades

RULE_LABEL = {"argmax": "most likely grade", "median": "median grade (half the chance above, half below)",
              "expected": "expected grade (probability-weighted average, rounded)"}
MIN_ROWS = 30   # below this, numbers are shown but flagged as unreliable
MIN_EVENTS = 5  # ranking metrics need at least this many events and non-events


def _band(v: float, cuts: list[tuple[float, str]]) -> str:
    for c, name in cuts:
        if v >= c:
            return name
    return cuts[-1][1]


AUC_BANDS = [(0.9, "Very strong"), (0.8, "Strong"), (0.7, "Good"), (0.6, "Fair"), (-1, "Weak")]
QWK_BANDS = [(0.8, "Very strong"), (0.6, "Strong"), (0.4, "Good"), (0.2, "Fair"), (-9, "Weak")]


def _pct(v: float, d: int = 0) -> str:
    return f"{round(v * 100, d) + 0.0:.{d}f}%"


def _num(v: float, d: int = 2) -> str:
    return f"{round(v, d) + 0.0:.{d}f}"  # + 0.0 turns -0.0 into 0.0


def _role_note(split: pd.Series) -> str:
    roles = set(split.astype(str))
    if roles == {"test"}:
        return "These rows were held out: the model never saw them while it was built."
    if roles == {"calibration"}:
        return "These rows were used to choose and fine-tune the model, so the numbers are a little optimistic."
    return "This selection mixes held-out rows with rows used to choose the model, so the numbers are a little optimistic."


def _timing_note(k: int, last: int) -> str:
    if k == 0:
        return "At week 0 the model only knows background and past records, so it has the least to go on."
    if k <= 4:
        return f"By week {k} only a little coursework and online activity exist, so predictions are still rough."
    if k >= last:
        return f"By week {k} nearly all coursework is in, so the model has the most evidence it will get."
    return f"By week {k} marks and activity have built up, which sharpens the predictions."


def _size_note(n: int, events: int | None = None) -> str | None:
    if n < MIN_ROWS:
        return f"Only {n} rows are in this selection, so these numbers can swing a lot; read them as rough."
    if events is not None and events < 20:
        return f"Only {events} students had the outcome here, so the list-quality score is unstable."
    return None


def _risk(cur: pd.DataFrame, k: int, last: int, svc) -> dict | None:
    if "risk_fw_p" not in cur.columns:
        return None
    d = cur[cur.y_event_fw.notna() & cur.risk_fw_p.notna() & ~cur.insufficient_history.astype(bool)]
    n, ev = len(d), int(d.y_event_fw.sum()) if len(d) else 0
    did = "failed or withdrew" if svc.manifest.get("has_withdrawals") else "failed"
    out: dict = {"key": "risk", "title": "At-risk prediction", "n": n, "events": ev,
                 "excluded_note": (f"{int(cur.insufficient_history.astype(bool).sum())} rows with too little history got a course baseline "
                                   "instead of a prediction and are left out.") if cur.insufficient_history.astype(bool).any() else None}
    if n == 0 and len(cur) and cur.insufficient_history.astype(bool).all():
        out.update({"verdict": "Not measured", "metrics": [],
                    "comment": f"At week {k} every student here got the course's usual rate, not a personal prediction, because there "
                               "was no earlier record to go on. There is nothing personal to measure yet."})
        return out
    if n == 0 or ev < MIN_EVENTS or n - ev < MIN_EVENTS:
        out.update({"verdict": "Not enough data", "metrics": [],
                    "comment": f"Accuracy can't be measured here: {n} scored rows, of whom {ev} {did}. Ranking needs at least "
                               f"{MIN_EVENTS} students on each side. Pick a wider selection, such as all courses."})
        return out
    y, p = d.y_event_fw.values, d.risk_fw_p.values
    m = binary_metrics(y, p)
    high = d.tier.values == "High - priority review" if "tier" in d.columns else np.zeros(n, bool)
    hp = float(y[high].mean()) if high.any() else None
    hr = float(y[high].sum() / y.sum()) if high.any() else None
    base_auc = None
    if "risk_fw_p_B0" in d.columns and d.risk_fw_p_B0.notna().all() and np.unique(d.risk_fw_p_B0).size > 1:
        base_auc = binary_metrics(y, d.risk_fw_p_B0.values)["roc_auc"]
    mean_p, rate = float(p.mean()), float(y.mean())
    out["metrics"] = [
        {"label": "Ranking (ROC-AUC)", "value": _num(m["roc_auc"]),
         "meaning": f"A student who later {did} was ranked above one who didn't {_pct(m['roc_auc'])} of the time. 50% is guessing."},
        {"label": "List quality (PR-AUC)", "value": _num(m["pr_auc"]),
         "meaning": f"How cleanly the riskiest students sit at the top. Guessing would score {rate:.2f} here."},
        {"label": "Predicted vs actual", "value": f"{_pct(mean_p)} vs {_pct(rate)}",
         "meaning": f"Average predicted chance compared with how many actually {did}."},
        {"label": "Probability error (Brier)", "value": f"{m['brier']:.3f}",
         "meaning": "Average squared gap between the chance given and what happened. Lower is better."},
    ]
    if hp is not None:
        out["metrics"] += [
            {"label": "Hit rate in High tier", "value": _pct(hp),
             "meaning": f"Of the {int(high.sum())} student{'s' if int(high.sum()) != 1 else ''} flagged High, this share actually {did}."},
            {"label": "Caught by High tier", "value": _pct(hr or 0.0), "meaning": f"Share of everyone who {did} that the High list reached. It is capped by advisor capacity."},
        ]
    out["raw"] = {"roc_auc": float(m["roc_auc"]), "pr_auc": float(m["pr_auc"]), "brier": float(m["brier"])}
    verdict = _band(m["roc_auc"], AUC_BANDS)
    why = [_timing_note(k, last)]
    if base_auc is not None and np.isfinite(base_auc):
        gain = m["roc_auc"] - base_auc
        why.append(f"The simple baseline rule ranked at {base_auc:.2f}, so the model adds {gain:+.2f}." if abs(gain) >= 0.01
                   else f"The simple baseline rule ranked about the same ({base_auc:.2f}), so the model adds little here.")
    gap = mean_p - rate
    if abs(gap) <= 0.03:
        why.append("Predicted chances match what happened, so a 30% can be read as about 3 in 10.")
    else:
        why.append(f"Chances ran {'high' if gap > 0 else 'low'} here ({_pct(mean_p)} expected, {_pct(rate)} happened), "
                   "often a sign this course or term behaved differently from the training data.")
    if rate < 0.05:
        why.append(f"Only {_pct(rate, 1)} {did} here. With so few, even a good ranking leaves many false alarms near the top, "
                   "which is why list quality looks low.")
    if hp is not None and int(high.sum()) < 10:
        why.append(f"Only {int(high.sum())} student{'s were' if int(high.sum()) != 1 else ' was'} flagged High here, too few to judge the list.")
    if hp is None:
        why.append(f"No one reached the High tier, because no predicted chance got to the {_pct(svc.elevated_cutoff(k), 1)} cut-off.")
    if svc.no_skill("risk_fw", k):
        why.append("No model beat chance when it was chosen at this week, so the dashboard shows the baseline instead.")
    if (sz := _size_note(n, ev)):
        why.append(sz)
    why.append(_role_note(d.split))
    out.update({"verdict": verdict, "comment": " ".join(why)})
    return out


def _grades(cur: pd.DataFrame, k: int, last: int, svc) -> dict | None:
    cols = [c for c in cur.columns if c.startswith("letter_p_")]
    if not cols:
        return None
    d = cur[cur.y_grade_index.notna() & cur[cols].notna().all(axis=1)]
    n = len(d)
    kind = svc.target_support()["letter"]["kind"]
    title = "Predicted grade" if kind != "proxy" else "Predicted outcome band (proxy)"
    if n < 10 or d.y_grade_index.nunique() < 2:
        return {"key": "grades", "title": title, "n": n, "verdict": "Not enough data", "metrics": [],
                "comment": f"Accuracy can't be measured here: {n} graded rows. Pick a wider selection, such as all courses."}
    P = d[cols].values
    y = d.y_grade_index.values.astype(int)
    rule = getattr(svc, "grade_rule", "argmax")
    m = ordinal_metrics(y, P, rule)
    most_common = float(np.bincount(y).max() / n)
    metrics = [
        {"label": "Grade agreement (kappa)", "value": _num(m["qwk"]),
         "meaning": "Agreement with the real grade, with credit for near misses. 0 is guessing, 1 is perfect."},
        {"label": "Exact grade right", "value": _pct(m["accuracy"]),
         "meaning": f"The predicted grade ({RULE_LABEL[rule]}) was the real one. Always guessing the commonest grade would get {_pct(most_common)}."},
        {"label": "Within one grade", "value": _pct(m["within_one"]), "meaning": "The predicted grade was the real one or one step away."},
    ]
    if rule != "argmax":
        metrics.append({"label": "Exact hits with the most likely grade", "value": _pct(float(np.mean(summarise_grades(P, "argmax") == y))),
                        "meaning": "For comparison: picking the single most likely grade gets more exact hits, but lands further off when it misses."})
    why = [_timing_note(k, last)]
    alerts = []
    if rule != "argmax":
        why.append(f"The predicted grade here is the {RULE_LABEL[rule]}, chosen because it lands closer to the real grade on average "
                   "for this dataset, at the cost of some exact hits.")
    if m["qwk"] < 0.1:
        why.append("Grade agreement is at chance level for this selection, so the grade predictions add nothing here.")
    if m["accuracy"] < most_common - 0.005:
        argmax_hits = float(np.mean(summarise_grades(P, "argmax") == y))
        alerts.append({"metric": "accuracy", "headline": f"Exact hits ({_pct(m['accuracy'])}) are below what always guessing the commonest "
                                                         f"grade would get ({_pct(most_common)}).",
                       "detail": ("The predicted grade is chosen to land close to the real grade, not to hit it exactly"
                                  + (f": picking the single most likely grade would get {_pct(argmax_hits)} exact hits instead. " if rule != "argmax" else ". ")
                                  + f"With {len(svc.labels)} possible grades, exact hits are a harsh measure. Judge the grade predictions by "
                                    "grade agreement (kappa) and within-one hits, and treat a single predicted grade as a rough guide.")})
    elif m["accuracy"] <= most_common + 0.02:
        why.append("Exact hits are no better than always guessing the commonest grade, so use the grade chances as a rough guide only.")
    if svc.no_skill("letter", k):
        why.append("No grade model beat chance when it was chosen at this week.")
    if (sz := _size_note(n)):
        why.append(sz)
    why.append(_role_note(d.split))
    return {"key": "grades", "title": title, "n": n, "verdict": _band(m["qwk"], QWK_BANDS), "metrics": metrics, "comment": " ".join(why),
            "raw": {"qwk": float(m["qwk"]), "accuracy": float(m["accuracy"]), "within_one": float(m["within_one"])}, "alerts": alerts}


def _interval_block(key: str, title: str, unit: str, y, pt, lo, hi, split, k: int, last: int, nominal: float) -> dict:
    n = len(y)
    u = f" {unit}" if unit else ""
    if n < 10:
        return {"key": key, "title": title, "n": n, "verdict": "Not enough data", "metrics": [],
                "comment": f"Accuracy can't be measured here: {n} rows with a known result."}
    m = regression_metrics(y, pt, lo, hi)
    typical = float(np.mean(np.abs(np.asarray(y) - np.mean(y))))
    metrics = [
        {"label": "Average miss (MAE)", "value": f"{m['mae']:.2f}{u}",
         "meaning": f"How far the estimate was from the real {title.lower()}, on average. Guessing the average for everyone would miss by {typical:.2f}."},
        {"label": "Inside the range", "value": _pct(m["coverage"]),
         "meaning": f"Share of real results that fell inside the predicted range. The aim is about {_pct(nominal)}."},
        {"label": "Range width", "value": f"{m['mean_width']:.1f}{u}", "meaning": "Average width of the predicted range. Narrower is more precise."},
    ]
    skill = 1 - m["mae"] / typical if typical > 0 else 0.0  # share of the guess-the-average error removed
    verdict = "Strong" if skill >= 0.4 else "Good" if skill >= 0.25 else "Fair" if skill >= 0.1 else "Weak"
    why = [_timing_note(k, last)]
    why.append(f"The estimate beats guessing the average by {typical - m['mae']:.2f}{u} ({_pct(skill)} less error)." if m["mae"] < typical
               else "The estimate is no better than guessing the average here.")
    cov = m["coverage"]
    if abs(cov - nominal) <= 0.07:
        why.append("The ranges are honest: about as many results fall inside as promised.")
    else:
        why.append(f"The ranges are too {'narrow' if cov < nominal else 'wide'} here ({_pct(cov)} inside instead of {_pct(nominal)}).")
    if (sz := _size_note(n)):
        why.append(sz)
    why.append(_role_note(split))
    return {"key": key, "title": title, "n": n, "verdict": verdict, "metrics": metrics, "comment": " ".join(why),
            "raw": {"mae": float(m["mae"]), "coverage": float(cov)}}


LABEL_OF = {"roc_auc": "ranking (ROC-AUC)", "pr_auc": "list quality (PR-AUC)", "brier": "probability error (Brier)",
            "qwk": "grade agreement (kappa)", "accuracy": "exact grade right", "within_one": "within one grade",
            "mae": "average miss (MAE)", "coverage": "share inside the range"}


def add_week_alerts(acc: dict, prev: dict | None, svc, k: int, kp: int) -> None:
    """Bold explanations wherever a result for this selection is worse than at the previous checkpoint."""
    from .alerts import GROUP_HEAD, build
    if not prev:
        return
    before = {g["key"]: g for g in prev.get("groups", []) if g.get("raw")}
    for g in acc.get("groups", []):
        p = before.get(g["key"])
        if not g.get("raw") or not p or g["key"] not in GROUP_HEAD:
            continue
        g.setdefault("alerts", [])
        g["alerts"] += build(svc, GROUP_HEAD[g["key"]], k, kp, g["raw"], p["raw"], g.get("n"), p.get("n"),
                             svc.settings.model.interval_coverage, LABEL_OF)


def selection_metrics(cur: pd.DataFrame, tp: pd.DataFrame | None, svc, k: int) -> dict:
    """All measurable accuracy results for one Class view selection."""
    last = max(svc.checkpoints)
    nominal = svc.settings.model.interval_coverage
    groups = [g for g in (_risk(cur, k, last, svc), _grades(cur, k, last, svc)) if g]
    if "score_proxy_pt" in cur.columns and "y_final_mark" in cur.columns:
        d = cur[cur.y_final_mark.notna() & cur.score_proxy_pt.notna()]
        if cur.y_grade_index.notna().any():
            d = d[d.y_grade_index.notna()]  # withdrawn students have no final mark to compare with
        kind = svc.target_support()["score_proxy"]["kind"]
        groups.append(_interval_block("marks", "Final course mark" if kind == "external" else "Coursework score", "points",
                                      d.y_final_mark.values, d.score_proxy_pt.values, d.score_proxy_lo.values, d.score_proxy_hi.values,
                                      d.split, k, last, nominal))
    if tp is not None and len(tp) and "gpa_pt" in tp.columns:
        d = tp[tp.y_term_gpa.notna()]
        groups.append(_interval_block("gpa", "Term GPA", "", d.y_term_gpa.values, d.gpa_pt.values, d.gpa_lo.values, d.gpa_hi.values,
                                      d.split, k, last, nominal))
    return {"groups": groups,
            "note": "Measured after the term, by comparing what the dashboard showed at this week with what really happened. "
                    "Advisors would not have these numbers at the time."}
