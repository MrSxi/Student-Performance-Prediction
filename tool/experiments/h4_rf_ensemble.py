"""H4: add a calibrated random forest to the risk ensemble (E2 = mean of calibrated B1, C1, RF).

Uses the baseline risk heads (B1, C1 and their calibrators unchanged). The RF is fitted on the training rows and
calibrated on the calibration term with the head's calibration method. E2 is kept in a cell only if it beats the
model the baseline would serve there (the incumbent) by the margin (+0.01 PR-AUC) on the calibration term. Development
test effects are computed afterwards, paired on identical rows.

    python experiments/h4_rf_ensemble.py ../research/experiments/H4.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studentpred.adapters import load_dataset  # noqa: E402
from studentpred.cli import _settings_for  # noqa: E402
from studentpred.features import build_snapshots  # noqa: E402
from studentpred.models.heads import fit_calibrator_checked  # noqa: E402
from studentpred.splits import assign, split_for  # noqa: E402

REAL = ["oulad", "kuleuven", "sed"]


def paired(df, fn, n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = df.groupby("student_id").indices
    ids = np.array(list(g))
    v = [fn(df.iloc[np.concatenate([g[i] for i in rng.choice(ids, len(ids))])]) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main(out: Path):
    cells, tests = [], []
    for ds in REAL:
        art = ROOT / "artifacts" / ds / (ROOT / "artifacts" / ds / "LATEST").read_text().strip()
        ev = json.loads((art / "evaluation.json").read_text())
        s = _settings_for(ds)
        b = load_dataset(ds, s)
        sp = split_for(b.tables["terms"], b.term_split, b.course_split)
        for k, ck in ev["checkpoints"].items():
            he = ck["heads"].get("risk_fw")
            if not he or he.get("no_skill"):
                continue
            head = joblib.load(art / "heads" / f"risk_fw_w{k}.joblib")
            E = build_snapshots(b, s, int(k)).enrollment
            E = E[E.y_event_fw.notna()].copy()
            E["split"] = assign(E, sp).values
            tr, cal, te = (E[E.split == x] for x in ("train", "calibration", "test"))
            Xtr = head.prep.tree(tr).apply(pd.to_numeric, errors="coerce").fillna(-1.0)
            rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1,
                                        random_state=s.model.seed).fit(Xtr, tr.y_event_fw.values.astype(int))
            def rf_raw(d):
                return rf.predict_proba(head.prep.tree(d).apply(pd.to_numeric, errors="coerce").fillna(-1.0))[:, 1]
            calib, note = fit_calibrator_checked(rf_raw(cal), cal.y_event_fw.values.astype(int), head.info.get("calibration_method", "sigmoid"))
            if calib is None or not head.is_calibrated("E1"):
                cells.append({"dataset": ds, "week": int(k), "skipped": f"RF or E1 not calibratable ({note})"})
                continue
            def e2(d):
                return (head.predict_proba(d, "B1") + head.predict_proba(d, "C1") + calib.transform(rf_raw(d))) / 3.0
            inc = he["selected_model"]
            yc = cal.y_event_fw.values
            pr_inc, pr_e2 = average_precision_score(yc, head.predict_proba(cal, inc)), average_precision_score(yc, e2(cal))
            keep = bool(pr_e2 >= pr_inc + 0.01)
            cells.append({"dataset": ds, "week": int(k), "incumbent": inc, "cal_pr_incumbent": float(pr_inc), "cal_pr_e2": float(pr_e2),
                          "cal_pr_rf": float(average_precision_score(yc, calib.transform(rf_raw(cal)))), "keep_e2": keep})
            if len(te) and te.y_event_fw.nunique() == 2:  # development test, after the decision
                d = pd.DataFrame({"y": te.y_event_fw.values, "inc": head.predict_proba(te, inc), "e2": e2(te), "student_id": te.student_id.values})
                tests.append({"dataset": ds, "week": int(k), "kept": keep, "incumbent": inc,
                              "pr_inc": float(average_precision_score(d.y, d.inc)), "pr_e2": float(average_precision_score(d.y, d.e2)),
                              "roc_inc": float(roc_auc_score(d.y, d.inc)), "roc_e2": float(roc_auc_score(d.y, d.e2)),
                              "pr_diff_ci": paired(d, lambda x: average_precision_score(x.y, x.e2) - average_precision_score(x.y, x.inc))})
            print(cells[-1], flush=True)
    real = [c for c in cells if "keep_e2" in c]
    decision = {"cells_where_e2_kept": [f"{c['dataset']} W{c['week']}" for c in real if c["keep_e2"]],
                "keep": any(c["keep_e2"] for c in real)}
    print("H4 decision (calibration term):", decision)
    out.write_text(json.dumps({"cells": cells, "decision": decision, "development_test": tests}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
