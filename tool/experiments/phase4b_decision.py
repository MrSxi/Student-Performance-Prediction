"""Phase 4b pre-registered adoption decision (research/experiments/PHASE4B_PLAN.md). Development data only.

A. Fresh replica folds: OPUS population, days 14 / 28 / 56, policy 'ours', 5 student-grouped folds with fold seed 11 (the
   fold test parts are never touched). Calibration part -> 75% choice rows / 25% score rows (by student, seed 1100 + fold).
B. Term-forward guard: the tool's own OULAD snapshots, risk head, weeks 4 / 8 / 12 / 16; train 2013B, choose on 2013J,
   score on 2014B (the tool's calibration term; the test term 2014J is not touched).

Deployed method = margin rule over {standard, + weekly patterns}. New method = paired rule over all four sets.
Every set is fitted once per (day or week, fold); both methods choose from the same fits.

    python experiments/phase4b_decision.py ../research/experiments/PHASE4B_DECISION.json
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from studentpred.adapters import load_dataset, oulad  # noqa: E402
from studentpred.cli import _settings_for  # noqa: E402
from studentpred.features import build_snapshots  # noqa: E402
from studentpred.replica import PROTECTED, _fit_one, _grouped_holdout, design_splits, pop_opus  # noqa: E402
from studentpred.training import (  # noqa: E402
    MARGIN,
    TOOL_FEATURE_SETS,
    choose_feature_set,
    choose_feature_set_paired,
    feature_sets,
)

FOLD_SEED, SCORE_SEED, SCORE_FRAC = 11, 1100, 0.25
DAYS = (14, 28, 56)
WEEKS = (4, 8, 12, 16)
GAIN, MIN_FOLDS, MAX_LOSS = 0.003, 4, 0.002


def compare(E: pd.DataFrame, num: list[str], cat: list[str], tr, choice, score, s, k: int) -> dict:
    """Fit every candidate set once; apply the deployed and the new rule; score both on the score rows."""
    key = MARGIN["risk"][0]
    sets = feature_sets(num)
    C, S = E.iloc[choice], E.iloc[score]
    yC, yS = C.y_event_fw.values.astype(int), S.y_event_fw.values.astype(int)
    fits = {n: _fit_one(E, cols, cat, tr, choice, s, k) for n, cols in sets}
    per = {n: {"selected_model": f[1], "choice_" + key: float(f[2].get(key, np.nan)), "no_skill": bool(f[3]),
               "score_roc_auc": float(roc_auc_score(yS, f[0].predict_proba(S, f[1])))} for n, f in fits.items()}
    dep = choose_feature_set("risk", [(n, per[n]["choice_" + key], per[n]["no_skill"]) for n in fits if n in TOOL_FEATURE_SETS])
    new, lower = choose_feature_set_paired([(n, f[0].predict_proba(C, f[1]), per[n]["choice_" + key], per[n]["no_skill"])
                                            for n, f in fits.items()], yC, C.student_id.astype(str).values)
    for n, lo in lower.items():
        per[n]["paired_lower_5pct"] = lo
    return {"rows": {"train": len(tr), "choice": len(choice), "score": len(score)}, "sets": per,
            "deployed": {"feature_set": dep, "roc_auc": per[dep]["score_roc_auc"]},
            "new": {"feature_set": new, "roc_auc": per[new]["score_roc_auc"]},
            "diff": per[new]["score_roc_auc"] - per[dep]["score_roc_auc"]}


def part_a(s, out: dict, save) -> None:
    bundle = oulad.build_replica(max_day=60)
    bundle = dataclasses.replace(bundle, score_release_lag_days={},
                                 categorical_context=[c for c in PROTECTED if c in bundle.tables["enrollments"].columns])
    for day in DAYS:
        k = max(1, day // 7)
        snap = build_snapshots(bundle, s, k, cutoff=day, population=pop_opus)
        E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
        cat = [c for c in snap.categorical_cols if c not in PROTECTED]
        g = E.student_id.astype(str).values
        for i, (fold, tr, calpart, _test_never_used) in enumerate(design_splits(E, "cv5", [], seed=FOLD_SEED)):
            tk = time.time()
            choice, score = _grouped_holdout(calpart, g, SCORE_FRAC, SCORE_SEED + i)
            rec = {"day": day, "fold": fold} | compare(E, snap.feature_cols, cat, tr, choice, score, s, k)
            out["A"].append(rec)
            print(f"A day {day} {fold}: deployed {rec['deployed']['feature_set']} {rec['deployed']['roc_auc']:.4f} | new "
                  f"{rec['new']['feature_set']} {rec['new']['roc_auc']:.4f} | diff {rec['diff']:+.4f} ({time.time() - tk:.0f}s)", flush=True)
            save()


def part_b(s, out: dict, save) -> None:
    bundle = load_dataset("oulad", s)
    for k in WEEKS:
        tk = time.time()
        snap = build_snapshots(bundle, s, k)
        E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
        t = E.term_id.astype(str).values
        tr, choice, score = (np.flatnonzero(t == x) for x in ("2013B", "2013J", "2014B"))
        rec = {"week": k, "cutoff_day": snap.cutoff} | compare(E, snap.feature_cols, snap.categorical_cols, tr, choice, score, s, k)
        out["B"].append(rec)
        print(f"B week {k}: deployed {rec['deployed']['feature_set']} {rec['deployed']['roc_auc']:.4f} | new "
              f"{rec['new']['feature_set']} {rec['new']['roc_auc']:.4f} | diff {rec['diff']:+.4f} ({time.time() - tk:.0f}s)", flush=True)
        save()


def main(out_path: Path) -> None:
    t0 = time.time()
    s = _settings_for("oulad")
    out: dict = {"A": [], "B": []}

    def save() -> None:
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    part_b(s, out, save)  # the shorter part first, so a problem shows early (order does not change any result)
    part_a(s, out, save)

    A = out["A"]
    folds = sorted({r["fold"] for r in A})
    fold_avg = {f: float(np.mean([r["diff"] for r in A if r["fold"] == f])) for f in folds}
    day_avg = {d: float(np.mean([r["diff"] for r in A if r["day"] == d])) for d in DAYS}
    gain, n_up = float(np.mean(list(fold_avg.values()))), sum(v > 0 for v in fold_avg.values())
    week_diff = {r["week"]: r["diff"] for r in out["B"]}
    checks = {"A_gain": {"value": gain, "threshold": GAIN, "pass": gain >= GAIN},
              "A_folds": {"value": n_up, "threshold": MIN_FOLDS, "pass": n_up >= MIN_FOLDS},
              "A_no_harm": {"value": min(day_avg.values()), "threshold": -MAX_LOSS, "pass": min(day_avg.values()) >= -MAX_LOSS},
              "B_no_week_worse": {"value": min(week_diff.values()), "threshold": -MAX_LOSS, "pass": min(week_diff.values()) >= -MAX_LOSS},
              "B_mean_not_negative": {"value": float(np.mean(list(week_diff.values()))), "threshold": 0.0,
                                      "pass": float(np.mean(list(week_diff.values()))) >= 0}}
    out["summary"] = {
        "fold_seed": FOLD_SEED, "score_seed": SCORE_SEED, "A_fold_avg_diff": fold_avg, "A_day_avg_diff": day_avg,
        "A_mean_roc_auc": {m: {d: float(np.mean([r[m]["roc_auc"] for r in A if r["day"] == d])) for d in DAYS} for m in ("deployed", "new")},
        "A_new_feature_sets": pd.Series([r["new"]["feature_set"] for r in A]).value_counts().to_dict(),
        "B_week_diff": week_diff, "B_new_feature_sets": {r["week"]: r["new"]["feature_set"] for r in out["B"]},
        "checks": checks, "decision": "ADOPT" if all(c["pass"] for c in checks.values()) else "DO NOT ADOPT",
        "seconds": round(time.time() - t0, 1)}
    save()
    print(json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
