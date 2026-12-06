"""Student-cluster bootstrap CI for the Frontiers 2013 -> 2014 replica (one fixed test year, so the across-seed spread
of the replica run does not include test-sample uncertainty). Calibration split seed 0, both feature policies.

    python experiments/temporal_bootstrap.py
"""
from __future__ import annotations

import dataclasses
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from studentpred.adapters import oulad  # noqa: E402
from studentpred.cli import _settings_for  # noqa: E402
from studentpred.features import RICH_FEATURES, build_snapshots  # noqa: E402
from studentpred.metrics import binary_metrics  # noqa: E402
from studentpred.models.heads import RiskHead  # noqa: E402
from studentpred.models.prep import gbdt_backend  # noqa: E402
from studentpred.replica import PROTECTED, design_splits, pop_frontiers  # noqa: E402
from studentpred.training import RISK_MODELS, _eligible, _select  # noqa: E402


def boot(y, p, g, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.Series(np.arange(len(y))).groupby(g).indices
    ids = np.array(list(idx))
    vals = []
    for _ in range(n):
        rows = np.concatenate([idx[i] for i in rng.choice(ids, len(ids))])
        vals.append(roc_auc_score(y[rows], p[rows]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


s = _settings_for("oulad")
b = dataclasses.replace(oulad.build_replica(max_day=60), score_release_lag_days={}, categorical_context=PROTECTED)
snap = build_snapshots(b, s, 4, cutoff=27, population=pop_frontiers)
E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
num = [f for f in snap.feature_cols if f not in RICH_FEATURES]
_, tr, cal, te = next(design_splits(E, "by_year5", ["2013B", "2013J"]))
for policy in ("ours", "with_protected"):
    cat = [c for c in snap.categorical_cols if policy == "with_protected" or c not in PROTECTED]
    T, C, X = E.iloc[tr], E.iloc[cal], E.iloc[te]
    head = RiskHead("t", num, cat, gbdt_backend(s.model.gbdt_backend), s.model.seed, 4, monotone=s.model.monotone_constraints).fit(
        T, T.y_event_fw.values.astype(int), T.student_id, C, C.y_event_fw.values.astype(int), s.model.tuning, s.model.calibration_method)
    yC = C.y_event_fw.values.astype(int)
    cm = {m: binary_metrics(yC, head.predict_proba(C, m)) for m in RISK_MODELS if m == "B0" or head.is_calibrated(m)}
    sel, _, _ = _select("risk", cm, {m for m in cm if _eligible("risk", m, cm[m], head)})
    y, g = X.y_event_fw.values.astype(int), X.student_id.astype(str).values
    for m in (sel, "C1", "E2"):
        p = head.predict_proba(X, m)
        lo, hi = boot(y, p, g)
        tag = "selected " if m == sel else ""
        print(f"{policy:15s} {tag}{m}: ROC-AUC {roc_auc_score(y, p):.4f} [95% student-cluster CI {lo:.4f}, {hi:.4f}]  (n={len(y)})")
