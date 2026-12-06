"""H2 (recalibrate the E1 average) and H3 (grade summary rule), from the stored baseline artifacts.

Decisions use the calibration term only (H2: 5-fold student-grouped cross-fitting on the calibration term). The
development-test effect is computed afterwards with a paired student-cluster bootstrap on identical rows.

    python experiments/h2_h3.py ../research/experiments/H2_H3.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studentpred.metrics import calibration_intercept_slope  # noqa: E402

REAL = ["oulad", "kuleuven", "sed"]
EPS = 1e-6


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def platt(p_fit, y_fit, p_apply):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p_fit)[:, None], y_fit)
    return m.predict_proba(logit(p_apply)[:, None])[:, 1]


def paired_boot(df: pd.DataFrame, fn, n=1000, seed=0):
    """Paired student-cluster bootstrap of fn(df_resampled) (a difference on identical rows)."""
    rng = np.random.default_rng(seed)
    g = df.groupby("student_id").indices
    ids = np.array(list(g))
    vals = []
    for _ in range(n):
        rows = np.concatenate([g[i] for i in rng.choice(ids, len(ids))])
        vals.append(fn(df.iloc[rows]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def latest(ds):
    v = (ROOT / "artifacts" / ds / "LATEST").read_text().strip()
    return ROOT / "artifacts" / ds / v


# ------------------------------------------------------------------ H2
def h2(datasets):
    cells, tests = [], []
    for ds in datasets:
        art = latest(ds)
        P = pd.read_parquet(art / "predictions.parquet")
        if "risk_fw_p_E1" not in P.columns:
            continue
        for k, g in P[P.y_event_fw.notna()].groupby("checkpoint"):
            cal, te = g[g.split == "calibration"], g[g.split == "test"]
            y = cal.y_event_fw.values
            if len(np.unique(y)) < 2 or len(cal) < 100:
                continue
            p = cal.risk_fw_p_E1.values
            cf = np.zeros(len(p))
            for a, b in GroupKFold(5).split(p, y, cal.student_id.astype(str)):
                cf[b] = platt(p[a], y[a], p[b]) if len(np.unique(y[a])) == 2 else p[b]
            cell = {"dataset": ds, "week": int(k), "n_cal": int(len(cal)),
                    "cal_logloss_raw": ll(y, p), "cal_logloss_crossfit": ll(y, cf),
                    "cal_brier_raw": float(np.mean((p - y) ** 2)), "cal_brier_crossfit": float(np.mean((cf - y) ** 2))}
            cell["improves"] = cell["cal_logloss_crossfit"] < cell["cal_logloss_raw"]
            cells.append(cell)
            # development test (computed after the decision inputs above): calibrator fitted on the full calibration term
            if len(te) and te.y_event_fw.nunique() == 2:
                q = platt(p, y, te.risk_fw_p_E1.values)
                d = pd.DataFrame({"y": te.y_event_fw.values, "raw": te.risk_fw_p_E1.values, "new": q, "student_id": te.student_id.values})
                tests.append({"dataset": ds, "week": int(k), "test_logloss_raw": ll(d.y, d.raw), "test_logloss_new": ll(d.y, d.new),
                              "test_brier_raw": float(np.mean((d.raw - d.y) ** 2)), "test_brier_new": float(np.mean((d.new - d.y) ** 2)),
                              "test_slope_raw": calibration_intercept_slope(d.y.values, d.raw.values)[1],
                              "test_slope_new": calibration_intercept_slope(d.y.values, d.new.values)[1],
                              "test_logloss_diff_ci": paired_boot(d, lambda x: ll(x.y, x.new) - ll(x.y, x.raw), n=300)})
    real = [c for c in cells if c["dataset"] in REAL]
    share = float(np.mean([c["improves"] for c in real])) if real else 0.0
    brier_ok = float(np.mean([c["cal_brier_crossfit"] - c["cal_brier_raw"] for c in real])) <= 0 if real else False
    decision = {"share_cells_improved": share, "mean_brier_not_worse": bool(brier_ok), "keep": bool(share >= 0.75 and brier_ok)}
    return {"cells": cells, "decision": decision, "development_test": tests}


# ------------------------------------------------------------------ H3
def summarise(P: np.ndarray, rule: str) -> np.ndarray:
    if rule == "argmax":
        return P.argmax(1)
    if rule == "median":
        return (np.cumsum(P, 1) >= 0.5).argmax(1)
    return np.clip(np.rint(P @ np.arange(P.shape[1])), 0, P.shape[1] - 1).astype(int)  # rounded expected grade


RULES = ["argmax", "median", "expected"]


def qwk(y, yhat, K):
    return float(cohen_kappa_score(y, yhat, weights="quadratic", labels=list(range(K)))) if len(np.unique(y)) > 1 else float("nan")


def h3(datasets):
    cells, store = [], {}
    for ds in datasets:
        art = latest(ds)
        ev = json.loads((art / "evaluation.json").read_text())
        S = pd.read_parquet(art / "snapshots.parquet")
        for k, ck in ev["checkpoints"].items():
            he = ck["heads"].get("letter")
            hp = art / "heads" / f"letter_w{k}.joblib"
            if not he or not hp.exists():
                continue
            head = joblib.load(hp)
            rows = S[(S.checkpoint == int(k)) & S.y_grade_index.notna()]
            split = rows.split if "split" in rows.columns else None
            if split is None:  # snapshots do not store the split; use the predictions file
                pr = pd.read_parquet(art / "predictions.parquet", columns=["enrollment_id", "checkpoint", "split"])
                rows = rows.merge(pr[pr.checkpoint == int(k)][["enrollment_id", "split"]], on="enrollment_id")
            K = head.K
            probs = {m: head.predict_proba(rows, m) for m in ("B0", "B1", "C1")}
            y = rows.y_grade_index.astype(int).values
            cal = (rows.split == "calibration").values
            for m in ("B1", "C1"):
                cells.append({"dataset": ds, "week": int(k), "model": m,
                              **{f"cal_qwk_{r}": qwk(y[cal], summarise(probs[m][cal], r), K) for r in RULES},
                              **{f"cal_exact_{r}": float(np.mean(summarise(probs[m][cal], r) == y[cal])) for r in RULES}})
            store[(ds, k)] = (rows, probs, y, cal, K, he)
    real = [c for c in cells if c["dataset"] in REAL]
    mean_q = {r: float(np.nanmean([c[f"cal_qwk_{r}"] for c in real])) for r in RULES}
    best = max(RULES, key=lambda r: mean_q[r])
    keep = best != "argmax" and mean_q[best] >= mean_q["argmax"] + 0.01
    rule = best if keep else "argmax"
    decision = {"mean_cal_qwk_by_rule": mean_q, "best_rule": best, "keep": bool(keep), "rule": rule}
    # development test: re-select with the chosen rule (calibration QWK, same eligibility), compare with the baseline
    tests = []
    if keep:
        for (ds, k), (rows, probs, y, cal, K, he) in store.items():
            te = ~cal
            if te.sum() < 30:
                continue
            ref_ll = float(-np.mean(np.log(np.clip(probs["B0"][cal][np.arange(cal.sum()), y[cal]], 1e-9, 1))))
            def cal_ok(m):
                q = qwk(y[cal], summarise(probs[m][cal], rule), K)
                l_ = float(-np.mean(np.log(np.clip(probs[m][cal][np.arange(cal.sum()), y[cal]], 1e-9, 1))))
                return q, (q > 0 and (m == "B0" or l_ < ref_ll))
            q0, ok0 = cal_ok("B0"); q1, ok1 = cal_ok("B1"); q2, ok2 = cal_ok("C1")
            if ok2 and q2 >= max(q1 if ok1 else -9, q0 if ok0 else -9) + 0.01:
                new = "C1"
            elif ok1 and (not ok0 or q1 >= q0 + 0.01):
                new = "B1"
            else:
                new = "B0"
            old = he["selected_model"]
            d = pd.DataFrame({"y": y[te], "old": summarise(probs[old][te], "argmax"), "new": summarise(probs[new][te], rule),
                              "student_id": rows.student_id.values[te]})
            tests.append({"dataset": ds, "week": int(k), "old_model": old, "new_model": new,
                          "test_qwk_old": qwk(d.y, d.old, K), "test_qwk_new": qwk(d.y, d.new, K),
                          "test_exact_old": float(np.mean(d.old == d.y)), "test_exact_new": float(np.mean(d.new == d.y)),
                          "test_within1_old": float(np.mean(np.abs(d.old - d.y) <= 1)), "test_within1_new": float(np.mean(np.abs(d.new - d.y) <= 1)),
                          "test_qwk_diff_ci": paired_boot(d, lambda x: qwk(x.y, x.new, K) - qwk(x.y, x.old, K), n=300)})
    return {"cells": cells, "decision": decision, "development_test": tests}


if __name__ == "__main__":
    out = Path(sys.argv[1])
    res = {"H2": h2(REAL + ["synthetic"]), "H3": h3(REAL + ["synthetic"])}
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("H2 decision:", res["H2"]["decision"])
    print("H3 decision:", res["H3"]["decision"])
