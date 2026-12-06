"""Phase 5 verdicts (research/experiments/PHASE5_PLAN.md), computed from one frozen replica run on fresh seeds.

Verdict rule (PLAN_BEAT_LITERATURE.md §1): WIN only if the mean is above the published value AND the lower 95% bound of the
mean is above it; LOSS if the upper bound is below it; otherwise TIE. Bounds: t-interval of the mean over the design's
splits (cv5, repeat10; approximate because splits share rows); for the 2013 -> 2014 design (one fixed test year) a
student-cluster bootstrap of the 5-seed mean (2000 resamples, seed 0).

    python experiments/phase5_confirm.py <replica output dir> ../research/experiments/PHASE5_CONFIRM.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

# OPUS (Oğul & Balcıoğlu 2026) PR-AUC, same rows as the ROC-AUC targets (TARGETS.md). Frontiers reports no PR-AUC.
PR_TARGETS = {("opus_cv", 14, "with_protected"): 0.713, ("opus_cv", 28, "with_protected"): 0.772,
              ("opus_cv", 42, "with_protected"): 0.791, ("opus_cv", 56, "with_protected"): 0.816, ("opus_cv", 28, "ours"): 0.760}
BOOT, BOOT_SEED = 2000, 0


def verdict(mean: float, lo: float, hi: float, target: float) -> str:
    return "WIN" if mean > target and lo > target else "LOSS" if hi < target else "TIE"


def cal_slope(y: np.ndarray, p: np.ndarray) -> float:
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    return float(LogisticRegression(C=1e6, max_iter=1000).fit(z, y).coef_[0, 0])


def boot_mean_over_splits(P: pd.DataFrame, metric) -> tuple[float, float]:
    """All splits share one test set: resample its students, recompute each split's metric, average over splits."""
    splits = list(P.split.unique())
    base = P[P.split == splits[0]].reset_index(drop=True)
    idx = base.groupby("student_id").indices
    ids = np.array(list(idx))
    order = {s: P[P.split == s].set_index("row").loc[base.row] for s in splits}  # same row order in every split
    rng = np.random.default_rng(BOOT_SEED)
    vals = []
    for _ in range(BOOT):
        rows = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        y = base.y.values[rows]
        vals.append(np.mean([metric(y, order[s].p_selected.values[rows]) for s in splits]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main(run_dir: Path, out_path: Path) -> None:
    r = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    rows = []
    for e in r["experiments"]:
        for pol, p in e["policies"].items():
            P = pd.read_parquet(run_dir / f"predictions_{e['key']}_day{e['day']}_{pol}.parquet")
            per = P.groupby("split", sort=False)
            roc = [roc_auc_score(d.y, d.p_selected) for _, d in per]
            pr = [average_precision_score(d.y, d.p_selected) for _, d in per]
            brier = [float(np.mean((d.p_selected - d.y) ** 2)) for _, d in per]
            slope = [cal_slope(d.y.values, d.p_selected.values) for _, d in per]
            fixed_test = e["design"] == "by_year5"
            out = {"key": e["key"], "day": e["day"], "design": e["design"], "policy": pol, "rows": e["rows"],
                   "expected_rows": e["expected_rows"], "n_splits": len(roc), "feature_sets": p.get("feature_sets"),
                   "selected_models": p.get("selected_models"), "brier_mean": float(np.mean(brier)), "cal_slope_mean": float(np.mean(slope))}
            for name, vals, metric in (("roc_auc", roc, roc_auc_score), ("pr_auc", pr, average_precision_score)):
                m = float(np.mean(vals))
                if fixed_test:
                    lo, hi = boot_mean_over_splits(P, metric)
                    how = "student-cluster bootstrap of the 5-seed mean"
                else:
                    s = p["summary"]["selected"][name]
                    lo, hi = s.get("mean_ci95", [m, m])
                    how = "t-interval of the mean over splits"
                out[name] = {"mean": m, "sd": float(np.std(vals, ddof=1)), "ci95": [lo, hi], "ci_method": how,
                             "min": float(np.min(vals)), "max": float(np.max(vals))}
            tgt = p.get("target")
            if tgt:
                out["roc_target"] = tgt
                out["roc_verdict"] = verdict(out["roc_auc"]["mean"], *out["roc_auc"]["ci95"], tgt["value"])
            prt = PR_TARGETS.get((e["key"], e["day"], pol))
            if prt is not None:
                out["pr_target"] = prt
                out["pr_verdict"] = verdict(out["pr_auc"]["mean"], *out["pr_auc"]["ci95"], prt)
            rows.append(out)
    # secondary (pre-registered): our no-protected-attribute model against the WITH-demographics targets
    by = {(x["key"], x["day"], x["policy"]): x for x in rows}
    for (key, day, pol), x in by.items():
        if pol == "ours" and (key, day, "with_protected") in by and "roc_target" in by[(key, day, "with_protected")]:
            t = by[(key, day, "with_protected")]["roc_target"]["value"]
            x["vs_with_demographics_target"] = {"target": t, "verdict": verdict(x["roc_auc"]["mean"], *x["roc_auc"]["ci95"], t)}
    out_path.write_text(json.dumps({"run_dir": str(run_dir), "fold_seed": r.get("fold_seed"), "seed_offset": r.get("seed_offset"),
                                    "rows": rows}, indent=2), encoding="utf-8")
    for x in rows:
        ci = x["roc_auc"]["ci95"]
        print(f"{x['key']:18s} day {x['day']:2d} {x['policy']:15s} ROC {x['roc_auc']['mean']:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] "
              f"target {x.get('roc_target', {}).get('value', '-')} -> {x.get('roc_verdict', '-')}"
              + (f" | vs with-demographics {x['vs_with_demographics_target']['target']} -> {x['vs_with_demographics_target']['verdict']}"
                 if "vs_with_demographics_target" in x else "")
              + (f" | PR {x['pr_auc']['mean']:.4f} vs {x['pr_target']} -> {x['pr_verdict']}" if "pr_target" in x else ""))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
