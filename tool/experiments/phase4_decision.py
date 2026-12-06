"""Phase 4 pre-registered adoption decision (research/experiments/PHASE4_PLAN.md). Development data only.

OPUS population, days 14 / 28 / 56, feature policy 'ours'. 5-fold student-grouped split with the NEW fold seed 7.
Each fold's test part is never touched. Inside each fold's development part the replica's 80/20 grouped split gives a
training part and a calibration part. The calibration part is split again, grouped by student (seed 700 + fold):
  * 75% "choice" rows: calibrators, model selection and the feature-set choice (exactly the replica method);
  * 25% "score" rows: never used for any fitting or choice, only to score the rule-selected model.
Every candidate feature set is fitted once per fold and day on identical rows; the deployed pool and the widened pool
then apply the same rule (training.choose_feature_set) to their own candidates.

Adoption needs all three: mean gain >= +0.003 ROC-AUC (average over the three days), at least 4 of 5 folds improve on
that average, and no single day worse by more than 0.002.

    python experiments/phase4_decision.py ../research/experiments/PHASE4_DECISION.json
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from studentpred.adapters import oulad  # noqa: E402
from studentpred.cli import _settings_for  # noqa: E402
from studentpred.features import build_snapshots  # noqa: E402
from studentpred.replica import (  # noqa: E402
    POOLS,
    PROTECTED,
    _fit_one,
    _grouped_holdout,
    design_splits,
    pool_sets,
    pop_opus,
)
from studentpred.training import MARGIN, choose_feature_set  # noqa: E402

FOLD_SEED = 7
SCORE_SEED = 700
SCORE_FRAC = 0.25
DAYS = (14, 28, 56)
GAIN, MIN_FOLDS, MAX_DAY_LOSS = 0.003, 4, 0.002


def main(out_path: Path) -> None:
    t0 = time.time()
    s = _settings_for("oulad")
    bundle = oulad.build_replica(max_day=60)
    bundle = dataclasses.replace(bundle, score_release_lag_days={},
                                 categorical_context=[c for c in PROTECTED if c in bundle.tables["enrollments"].columns])
    key = MARGIN["risk"][0]
    rows: list[dict] = []
    for day in DAYS:
        k = max(1, day // 7)
        snap = build_snapshots(bundle, s, k, cutoff=day, population=pop_opus)
        E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
        cat = [c for c in snap.categorical_cols if c not in PROTECTED]
        sets = pool_sets(snap.feature_cols, "widened")
        g = E.student_id.astype(str).values
        for i, (fold, tr, calpart, _test_never_used) in enumerate(design_splits(E, "cv5", [], seed=FOLD_SEED)):
            tk = time.time()
            choice, score = _grouped_holdout(calpart, g, SCORE_FRAC, SCORE_SEED + i)
            S = E.iloc[score]
            yS = S.y_event_fw.values.astype(int)
            fits = {n: _fit_one(E, cols, cat, tr, choice, s, k) for n, cols in sets}
            per_set = {n: {"selected_model": f[1], "choice_" + key: float(f[2].get(key, np.nan)), "no_skill": bool(f[3]),
                           "score_roc_auc": float(roc_auc_score(yS, f[0].predict_proba(S, f[1]))),
                           "n_features": len(cols)} for (n, cols), f in zip(sets, fits.values(), strict=True)}
            rec: dict = {"day": day, "fold": fold, "rows": {"train": len(tr), "choice": len(choice), "score": len(score)},
                         "score_event_rate": float(yS.mean()), "sets": per_set}
            for pool in ("deployed", "widened"):
                cands = [n for n, _ in sets if n in POOLS[pool]]
                chosen = choose_feature_set("risk", [(n, per_set[n]["choice_" + key], per_set[n]["no_skill"]) for n in cands])
                rec[pool] = {"feature_set": chosen, "selected_model": per_set[chosen]["selected_model"],
                             "roc_auc": per_set[chosen]["score_roc_auc"]}
            rec["diff"] = rec["widened"]["roc_auc"] - rec["deployed"]["roc_auc"]
            rows.append(rec)
            print(f"day {day} {fold}: deployed {rec['deployed']['feature_set']} {rec['deployed']['roc_auc']:.4f} | "
                  f"widened {rec['widened']['feature_set']} {rec['widened']['roc_auc']:.4f} | diff {rec['diff']:+.4f} "
                  f"({time.time() - tk:.0f}s)", flush=True)
            out_path.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")

    folds = sorted({r["fold"] for r in rows})
    fold_avg = {f: float(np.mean([r["diff"] for r in rows if r["fold"] == f])) for f in folds}
    day_avg = {d: float(np.mean([r["diff"] for r in rows if r["day"] == d])) for d in DAYS}
    gain = float(np.mean(list(fold_avg.values())))
    n_up = sum(v > 0 for v in fold_avg.values())
    checks = {"gain": {"value": gain, "threshold": GAIN, "pass": gain >= GAIN},
              "folds": {"value": n_up, "threshold": MIN_FOLDS, "pass": n_up >= MIN_FOLDS},
              "no_harm": {"value": min(day_avg.values()), "threshold": -MAX_DAY_LOSS,
                          "pass": min(day_avg.values()) >= -MAX_DAY_LOSS}}
    decision = "ADOPT" if all(c["pass"] for c in checks.values()) else "DO NOT ADOPT"
    summary = {"fold_seed": FOLD_SEED, "score_seed": SCORE_SEED, "score_frac": SCORE_FRAC, "days": list(DAYS),
               "fold_avg_diff": fold_avg, "day_avg_diff": day_avg, "checks": checks, "decision": decision,
               "mean_roc_auc": {p: {d: float(np.mean([r[p]["roc_auc"] for r in rows if r["day"] == d])) for d in DAYS}
                                for p in ("deployed", "widened")},
               "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
