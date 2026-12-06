"""Literature-style benchmark: score the tool's risk models the way published studies do, so results can be compared.

COMPARISON ONLY. Nothing here is used by the dashboard or by `train`; the tool keeps its strict term-forward
evaluation. Published OULAD studies usually (a) split students at random across all presentations, or train on one
year and test on the next, and (b) treat assessment scores as visible on the submission day. This module re-runs the
same risk head (B1 logistic, C1 gradient boosting, same features, same calibration) under those protocols, plus a
plain random forest as a literature reference model, and reports ROC-AUC, PR-AUC, accuracy and F1.

Protocols (each run with the realistic score-release lag and with scores visible on submission):
  strict_term   the tool's own split: train on the adapter's training terms, calibrate on the next term, test on the last
  by_year       train/calibrate on the earlier terms (students split 80/20), test on all later terms (e.g. 2013 -> 2014)
  random        all presentations pooled; students split 64/16/20 (train/calibration/test); no student on two sides
"""

from __future__ import annotations

import dataclasses
import json
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from . import paths
from .adapters import load_dataset
from .config import Settings
from .features import ASM_PREFIX, build_snapshots
from .metrics import binary_metrics, bootstrap_ci
from .models.heads import RiskHead
from .models.prep import gbdt_backend
from .splits import split_for

PROTOCOLS = ("strict_term", "by_year", "random")
MODELS = ("B1", "C1", "E1", "E2", "RF", "selected")
DEFAULT_CHECKPOINTS = (2, 4, 8)  # cut-off days 13, 27, 55: the literature's day 14, 28 and 56

# Published OULAD results for the same event (Fail or Withdrawn, enrollments still registered at the cut-off).
LITERATURE = [
    {"study": "Frontiers in Education 2026 (doi 10.3389/feduc.2026.1917092)", "protocol": "by_year", "scores": "on submission",
     "day": 28, "roc_auc": 0.747, "note": "2013 -> 2014, random forest (selected); HistGB 0.735, average precision 0.659"},
    {"study": "Frontiers in Education 2026", "protocol": "by_year", "scores": "excluded", "day": 28, "roc_auc": 0.705,
     "note": "2013 -> 2014, HistGB, early scores removed because OULAD has no release dates"},
    {"study": "Frontiers in Education 2026", "protocol": "random", "scores": "on submission", "day": 28, "roc_auc": 0.7747,
     "note": "student-grouped 80/20, average precision 0.7457"},
    {"study": "OPUS Journal of Society Research 2025 (dergipark 1948539)", "protocol": "random", "scores": "on submission",
     "day": 14, "roc_auc": 0.747, "note": "student-disjoint test set"},
    {"study": "OPUS Journal of Society Research 2025", "protocol": "random", "scores": "on submission", "day": 28, "roc_auc": 0.790,
     "note": "gradient boosting; PR-AUC 0.770, accuracy 0.724, F1 0.656"},
    {"study": "OPUS Journal of Society Research 2025", "protocol": "random", "scores": "on submission", "day": 56, "roc_auc": 0.835,
     "note": "student-disjoint test set"},
]


def student_partition(student_ids: pd.Series, fractions: dict[str, float], seed: int) -> dict[str, str]:
    """Deterministic student -> part map (no student in two parts). `fractions` are taken in order and must sum to 1."""
    ids = np.array(sorted(set(student_ids.astype(str))))
    rng = np.random.default_rng(seed)
    ids = ids[rng.permutation(len(ids))]
    out, start = {}, 0
    names = list(fractions)
    for i, name in enumerate(names):
        end = len(ids) if i == len(names) - 1 else start + int(round(fractions[name] * len(ids)))
        out.update({s: name for s in ids[start:end]})
        start = end
    return out


def assign_protocol(E: pd.DataFrame, protocol: str, term_split, seed: int) -> pd.Series:
    """Train / calibration / test labels for each enrollment row under one protocol."""
    sid = E.student_id.astype(str)
    if protocol == "strict_term":
        out = pd.Series("unused", index=E.index)
        out[E.term_id.isin(term_split.train)] = "train"
        out[E.term_id.isin(term_split.calibration)] = "calibration"
        out[E.term_id.isin(term_split.test)] = "test"
        return out
    if protocol == "by_year":
        early = E.term_id.isin(term_split.train)
        part = sid.map(student_partition(sid[early], {"train": 0.8, "calibration": 0.2}, seed))
        return pd.Series(np.where(early, part, "test"), index=E.index)
    if protocol == "random":
        return sid.map(student_partition(sid, {"test": 0.2, "calibration": 0.16, "train": 0.64}, seed))
    raise ValueError(f"unknown protocol {protocol!r}")


def _rf(tr: pd.DataFrame, y: np.ndarray, head: RiskHead, seed: int) -> RandomForestClassifier:
    # the most common model in the reviewed studies, with library defaults as they usually report it
    X = head.prep.tree(tr).apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=-1, random_state=seed).fit(X, y)


def _scores(y: np.ndarray, p: np.ndarray, students: np.ndarray, boots: int, seed: int) -> dict:
    yhat = (p >= 0.5).astype(int)
    out: dict = {"n": int(len(y)), "events": int(y.sum()), "base_rate": float(y.mean()),
           "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "accuracy": float(accuracy_score(y, yhat)), "balanced_accuracy": float(balanced_accuracy_score(y, yhat)),
           "f1": float(f1_score(y, yhat, zero_division=0))}
    light = lambda d: {"roc_auc": float(roc_auc_score(d.y, d.p)), "pr_auc": float(average_precision_score(d.y, d.p))}  # noqa: E731
    out["ci95"] = bootstrap_ci(pd.DataFrame({"y": y, "p": p, "student_id": students}), light, ["roc_auc", "pr_auc"],
                               resamples=boots, seed=seed)
    return out


def run_protocol(E: pd.DataFrame, num: list[str], cat: list[str], protocol: str, term_split, settings: Settings,
                 checkpoint: int, boots: int) -> dict:
    seed = settings.model.seed
    R = E[E.y_event_fw.notna()].copy()
    R["part"] = assign_protocol(R, protocol, term_split, seed).values
    tr, cal, te = (R[R.part == s] for s in ("train", "calibration", "test"))
    if min(len(tr), len(cal), len(te)) == 0 or tr.y_event_fw.nunique() < 2 or te.y_event_fw.nunique() < 2:
        return {"skipped": "a part is empty or has only one outcome"}
    y_tr, y_cal, y_te = (d.y_event_fw.values.astype(int) for d in (tr, cal, te))
    head = RiskHead(f"bench_{protocol}_w{checkpoint}", num, cat, gbdt_backend(settings.model.gbdt_backend), seed, checkpoint,
                    monotone=settings.model.monotone_constraints).fit(tr, y_tr, tr.student_id, cal, y_cal, settings.model.tuning,
                                                                      settings.model.calibration_method)
    rf = _rf(tr, y_tr, head, seed)
    Xte = head.prep.tree(te).apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    preds = {"B1": head.predict_proba(te, "B1"), "C1": head.predict_proba(te, "C1"), "RF": rf.predict_proba(Xte)[:, 1]}
    for ens in ("E1", "E2"):
        if head.is_calibrated(ens):
            preds[ens] = head.predict_proba(te, ens)
    # the model the tool's own rule picks on this protocol's calibration part (no look at the test rows)
    from .training import RISK_MODELS, _eligible, _select
    cal_metrics = {m: binary_metrics(y_cal, head.predict_proba(cal, m)) for m in RISK_MODELS if m in ("B0",) or head.is_calibrated(m)}
    elig = {m for m in cal_metrics if _eligible("risk", m, cal_metrics[m], head)}
    sel, _, _ = _select("risk", cal_metrics, elig)
    preds["selected"] = head.predict_proba(te, sel)
    students = te.student_id.astype(str).values
    res = {"rows": {"train": int(len(tr)), "calibration": int(len(cal)), "test": int(len(te))},
           "test_students_also_in_training": float(pd.Series(students).isin(set(tr.student_id.astype(str))).mean()),
           "models": {m: _scores(y_te, p, students, boots, seed) for m, p in preds.items()}, "selected_model": sel}
    return res


def run(dataset_id: str, settings: Settings, checkpoints=DEFAULT_CHECKPOINTS, protocols=PROTOCOLS, boots: int = 200,
        bundle=None, out_root: Path | None = None, log=print) -> Path:
    t0 = time.time()
    bundle = bundle or load_dataset(dataset_id, settings)
    term_split = split_for(bundle.tables["terms"], bundle.term_split, bundle.course_split)
    if term_split.unit != "term":
        raise ValueError("the literature benchmark needs a dataset split by term")
    lag_variants = {"release_lag": bundle.score_release_lag_days, "on_submission": {}}
    results: dict = {"dataset_id": dataset_id, "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                     "purpose": "comparison with published studies only; the tool's own evaluation is unchanged",
                     "event": "Fail, or Withdrawn after the cut-off; enrollments withdrawn or unregistered by the cut-off are excluded",
                     "split_terms": {"train": term_split.train, "calibration": term_split.calibration, "test": term_split.test},
                     "score_release_lag_days": bundle.score_release_lag_days, "models": {
                         "B1": "tool's logistic model (calibrated)", "C1": "tool's gradient boosting (calibrated)",
                         "E1": "average of the calibrated B1 and C1 (the tool's ensemble)",
                         "E2": "average of the calibrated B1, C1 and the head's random forest",
                         "selected": "the model the tool's selection rule picks on this protocol's calibration part (decided without the test rows)",
                         "RF": "random forest, 300 trees, uncalibrated (literature reference)"},
                     "literature": LITERATURE, "runs": []}
    for lag_name, lags in lag_variants.items():
        b = dataclasses.replace(bundle, score_release_lag_days=dict(lags))
        for k in checkpoints:
            snap = build_snapshots(b, settings, k)
            for protocol in protocols:
                tk = time.time()
                # assessment-detail columns were not adopted (Phase 4), so the benchmark keeps its pre-Phase 4 features
                num = [c for c in snap.feature_cols if not c.startswith(ASM_PREFIX)]
                res = run_protocol(snap.enrollment, num, snap.categorical_cols, protocol, term_split, settings, k, boots)
                results["runs"].append({"checkpoint": k, "cutoff_day": snap.cutoff, "protocol": protocol, "scores": lag_name, **res})
                best: tuple = max(res.get("models", {}).items(), key=lambda kv: kv[1]["roc_auc"], default=(None, {}))
                log(f"[benchmark] week {k} {protocol:11s} {lag_name:13s} best {best[0]} ROC-AUC "
                    f"{best[1].get('roc_auc', float('nan')):.3f}  ({time.time() - tk:.0f}s)")
    out = (out_root or paths.ARTIFACT_DIR) / "benchmarks" / f"{dataset_id}-literature-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    results["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "RESULTS.md").write_text(report_markdown(results), encoding="utf-8")
    log(f"[benchmark] done in {time.time() - t0:.0f}s -> {out}")
    return out


def report_markdown(r: dict) -> str:
    def cell(m: dict, key: str) -> str:
        ci = m.get("ci95", {}).get(key)
        return f"{m[key]:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else "")
    L = [f"# Literature-style benchmark: {r['dataset_id']} ({r['created_at']})\n",
         f"Comparison only; the tool's own evaluation is unchanged. Event: {r['event']}. Brackets: 95% student-cluster bootstrap.\n",
         "| Week (cut-off day) | Protocol | Scores | Test rows (events) | Test students also in training | Model | ROC-AUC | PR-AUC | Accuracy | Balanced acc. | F1 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run in r["runs"]:
        if "skipped" in run:
            L.append(f"| {run['checkpoint']} ({run['cutoff_day']}) | {run['protocol']} | {run['scores']} | skipped: {run['skipped']} |||||||")
            continue
        for name, m in run["models"].items():
            label = f"selected by the rule ({run.get('selected_model')})" if name == "selected" else name
            L.append(f"| {run['checkpoint']} ({run['cutoff_day']}) | {run['protocol']} | {run['scores']} | {m['n']:,} ({m['events']:,}) | "
                     f"{run['test_students_also_in_training']:.0%} | {label} | {cell(m, 'roc_auc')} | {cell(m, 'pr_auc')} | "
                     f"{m['accuracy']:.3f} | {m['balanced_accuracy']:.3f} | {m['f1']:.3f} |")
    L += ["\n## Published results on the same event\n", "| Study | Protocol | Scores | Day | ROC-AUC | Note |", "|---|---|---|---|---|---|"]
    L += [f"| {x['study']} | {x['protocol']} | {x['scores']} | {x['day']} | {x['roc_auc']:.3f} | {x['note']} |" for x in r["literature"]]
    return "\n".join(L) + "\n"
