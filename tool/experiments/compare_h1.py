"""H1 decision and development-test effect.

Decision (pre-registered, EXPERIMENT_PLAN.md): compare C1's calibration-term primary metric, baseline vs wide grid, in
every (real dataset, week, head) cell. Keep if the mean change is positive, at least 60% of cells improve, no cell gets
worse by more than the margin, and training time is at most 3x. Only after that, the development-test change of the
*selected* model is computed with a paired student-cluster bootstrap on identical rows.

    python experiments/compare_h1.py <scratch dir> ../research/experiments/H1.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
REAL = ["oulad", "kuleuven", "sed"]
KEY = {"risk": ("pr_auc", 1), "ordinal": ("qwk", 1), "regression": ("mae", -1)}


def margin_ok(kind, new, old):
    """True when 'new' is not worse than 'old' by more than the selection margin."""
    if kind == "regression":
        return new <= old * 1.01
    return new >= old - 0.01


def paired(df, fn, n=300, seed=0):
    rng = np.random.default_rng(seed)
    g = df.groupby("student_id").indices
    ids = np.array(list(g))
    v = [fn(df.iloc[np.concatenate([g[i] for i in rng.choice(ids, len(ids))])]) for _ in range(n)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main(scratch: Path, out: Path):
    cells, timing, tests = [], {}, []
    for ds in REAL + ["synthetic"]:
        cand = sorted((scratch / ds).glob(f"{ds}-*"))
        if not cand:
            continue
        var = cand[-1]
        meta = json.loads((var / "h1_meta.json").read_text())
        base = ROOT / "artifacts" / ds / meta["baseline"]
        eb, ev = (json.loads((p / "evaluation.json").read_text()) for p in (base, var))
        tb = json.loads((base / "manifest.json").read_text()).get("training_seconds")
        timing[ds] = {"baseline_s": tb, "wide_s": meta["seconds"]}
        for k, ck in ev["checkpoints"].items():
            for h, hv in ck["heads"].items():
                hb = eb["checkpoints"][k]["heads"].get(h)
                if not hb or hv["kind"] not in KEY:
                    continue
                key, sign = KEY[hv["kind"]]
                cb, cv = hb["models"]["C1"]["calibration"].get(key), hv["models"]["C1"]["calibration"].get(key)
                if cb is None or cv is None:
                    continue
                cells.append({"dataset": ds, "week": int(k), "head": h, "kind": hv["kind"], "metric": key,
                              "c1_cal_baseline": cb, "c1_cal_wide": cv, "delta": (cv - cb) * sign,
                              "within_margin": margin_ok(hv["kind"], cv, cb),
                              "params_baseline": hb.get("info", {}).get("gbdt_params"), "params_wide": hv.get("info", {}).get("gbdt_params"),
                              "selected_baseline": hb["selected_model"], "selected_wide": hv["selected_model"]})
    real = [c for c in cells if c["dataset"] in REAL]
    # relative deltas so MAE cells do not dominate
    rel = [c["delta"] / (abs(c["c1_cal_baseline"]) if c["kind"] == "regression" else 1.0) for c in real]
    slow = max((t["wide_s"] / t["baseline_s"]) for d, t in timing.items() if d in REAL and t["baseline_s"])
    decision = {"mean_delta_relative": float(np.mean(rel)), "share_improved": float(np.mean([c["delta"] > 0 for c in real])),
                "worse_than_margin": [f"{c['dataset']} W{c['week']} {c['head']}" for c in real if not c["within_margin"]],
                "max_time_ratio": float(slow)}
    decision["keep"] = bool(decision["mean_delta_relative"] > 0 and decision["share_improved"] >= 0.6
                            and not decision["worse_than_margin"] and slow <= 3.0)
    print("H1 decision (calibration term):", json.dumps(decision, indent=1))
    # ---- development test (after the decision): selected models, identical rows
    for ds in REAL:
        cand = sorted((scratch / ds).glob(f"{ds}-*"))
        if not cand:
            continue
        var = cand[-1]
        base = ROOT / "artifacts" / ds / json.loads((var / "h1_meta.json").read_text())["baseline"]
        pb, pv = (pd.read_parquet(p / "predictions.parquet") for p in (base, var))
        keys = ["enrollment_id", "checkpoint"]
        m = pb[pb.split == "test"].merge(pv[pv.split == "test"], on=keys, suffixes=("_b", "_v"))
        for k, g in m.groupby("checkpoint"):
            r = g[g.y_event_fw_b.notna() & g.risk_fw_p_b.notna() & g.risk_fw_p_v.notna()]
            if len(r) and r.y_event_fw_b.nunique() == 2:
                d = pd.DataFrame({"y": r.y_event_fw_b.values, "b": r.risk_fw_p_b.values, "v": r.risk_fw_p_v.values, "student_id": r.student_id_b.values})
                tests.append({"dataset": ds, "week": int(k), "head": "risk_fw",
                              "pr_auc_b": float(average_precision_score(d.y, d.b)), "pr_auc_v": float(average_precision_score(d.y, d.v)),
                              "roc_auc_b": float(roc_auc_score(d.y, d.b)), "roc_auc_v": float(roc_auc_score(d.y, d.v)),
                              "brier_b": float(np.mean((d.b - d.y) ** 2)), "brier_v": float(np.mean((d.v - d.y) ** 2)),
                              "pr_auc_diff_ci": paired(d, lambda x: average_precision_score(x.y, x.v) - average_precision_score(x.y, x.b))})
            if "score_proxy_pt_b" in g.columns:
                s = g[g.y_final_mark_b.notna() & g.score_proxy_pt_b.notna()]
                if len(s):
                    d = pd.DataFrame({"y": s.y_final_mark_b.values, "b": s.score_proxy_pt_b.values, "v": s.score_proxy_pt_v.values, "student_id": s.student_id_b.values})
                    tests.append({"dataset": ds, "week": int(k), "head": "score_proxy",
                                  "mae_b": float(np.mean(np.abs(d.b - d.y))), "mae_v": float(np.mean(np.abs(d.v - d.y))),
                                  "mae_diff_ci": paired(d, lambda x: np.mean(np.abs(x.v - x.y)) - np.mean(np.abs(x.b - x.y)))})
    out.write_text(json.dumps({"cells": cells, "timing": timing, "decision": decision, "development_test": tests}, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
