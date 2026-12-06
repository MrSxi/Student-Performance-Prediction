"""H3b (added after H3 was rejected; per-dataset grade summary rule chosen on the calibration term).

The rule for each dataset is the one with the highest mean calibration-term QWK over its B1 and C1 grade models,
kept only if it beats argmax by the margin (0.01). Exact-grade accuracy is reported as the trade-off.

    python experiments/h3b_per_dataset.py ../research/experiments/H3B.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2_h3 as base  # noqa: E402

if __name__ == "__main__":
    res = base.h3(base.REAL + ["synthetic"])
    cells = pd.DataFrame(res["cells"])
    rules = {}
    for ds, g in cells.groupby("dataset"):
        mean_q = {r: float(g[f"cal_qwk_{r}"].mean()) for r in base.RULES}
        best = max(base.RULES, key=lambda r: mean_q[r])
        keep = best != "argmax" and mean_q[best] >= mean_q["argmax"] + 0.01
        rules[ds] = {"mean_cal_qwk": mean_q, "mean_cal_exact": {r: float(g[f"cal_exact_{r}"].mean()) for r in base.RULES},
                     "rule": best if keep else "argmax", "keep": bool(keep)}
    print("H3b decisions (calibration term):", {d: (v["rule"], v["keep"]) for d, v in rules.items()})
    # development test for datasets whose rule changed, with the same re-selection as H3
    tests = []
    for ds, v in rules.items():
        if not v["keep"]:
            continue
        art = base.latest(ds)
        import joblib
        ev = json.loads((art / "evaluation.json").read_text())
        S = pd.read_parquet(art / "snapshots.parquet")
        pr = pd.read_parquet(art / "predictions.parquet", columns=["enrollment_id", "checkpoint", "split"])
        for k, ck in ev["checkpoints"].items():
            he = ck["heads"].get("letter")
            if not he:
                continue
            head = joblib.load(art / "heads" / f"letter_w{k}.joblib")
            rows = S[(S.checkpoint == int(k)) & S.y_grade_index.notna()].merge(
                pr[pr.checkpoint == int(k)][["enrollment_id", "split"]], on="enrollment_id")
            K, y = head.K, rows.y_grade_index.astype(int).values
            cal = (rows.split == "calibration").values
            probs = {m: head.predict_proba(rows, m) for m in ("B0", "B1", "C1")}
            rule = v["rule"]
            ref_ll = float(-np.mean(np.log(np.clip(probs["B0"][cal][np.arange(cal.sum()), y[cal]], 1e-9, 1))))

            def cal_ok(m):
                q = base.qwk(y[cal], base.summarise(probs[m][cal], rule), K)
                l_ = float(-np.mean(np.log(np.clip(probs[m][cal][np.arange(cal.sum()), y[cal]], 1e-9, 1))))
                return q, (q > 0 and (m == "B0" or l_ < ref_ll))
            (q0, ok0), (q1, ok1), (q2, ok2) = cal_ok("B0"), cal_ok("B1"), cal_ok("C1")
            if ok2 and q2 >= max(q1 if ok1 else -9, q0 if ok0 else -9) + 0.01:
                new = "C1"
            elif ok1 and (not ok0 or q1 >= q0 + 0.01):
                new = "B1"
            else:
                new = "B0"
            te = ~cal
            old = he["selected_model"]
            d = pd.DataFrame({"y": y[te], "old": base.summarise(probs[old][te], "argmax"), "new": base.summarise(probs[new][te], rule),
                              "student_id": rows.student_id.values[te]})
            tests.append({"dataset": ds, "week": int(k), "rule": rule, "old_model": old, "new_model": new,
                          "test_qwk_old": base.qwk(d.y, d.old, K), "test_qwk_new": base.qwk(d.y, d.new, K),
                          "test_qwk_diff_ci": base.paired_boot(d, lambda x: base.qwk(x.y, x.new, K) - base.qwk(x.y, x.old, K), n=300),
                          "test_exact_old": float(np.mean(d.old == d.y)), "test_exact_new": float(np.mean(d.new == d.y)),
                          "test_within1_old": float(np.mean(np.abs(d.old - d.y) <= 1)), "test_within1_new": float(np.mean(np.abs(d.new - d.y) <= 1))})
    Path(sys.argv[1]).write_text(json.dumps({"decisions": rules, "development_test": tests}, indent=2), encoding="utf-8")
    for t in tests:
        print(f"{t['dataset']} W{t['week']}: {t['old_model']}/argmax QWK {t['test_qwk_old']:.3f} -> {t['new_model']}/{t['rule']} {t['test_qwk_new']:.3f} "
              f"(diff CI {t['test_qwk_diff_ci'][0]:+.3f}..{t['test_qwk_diff_ci'][1]:+.3f}); exact {t['test_exact_old']:.3f} -> {t['test_exact_new']:.3f}; "
              f"within one {t['test_within1_old']:.3f} -> {t['test_within1_new']:.3f}")
