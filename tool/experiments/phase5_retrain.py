"""Phase 5 step 4 (research/experiments/PHASE5_PLAN.md): retrain every dataset with the frozen code and compare with the
deployed models. Writes to artifacts/benchmarks/phase5-retrain-<time>/ so the deployed models (artifacts/<dataset>/LATEST)
are never touched.

    python experiments/phase5_retrain.py ../research/experiments/PHASE5_RETRAIN.json
"""
from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from studentpred.cli import _settings_for  # noqa: E402
from studentpred.training import train  # noqa: E402

DATASETS = ("oulad", "kuleuven", "sed", "synthetic")
TEST_KEYS = {"risk_fw": ("roc_auc", "pr_auc", "brier", "calibration_slope"), "risk_gpa": ("roc_auc", "pr_auc", "brier"),
             "letter": ("qwk", "accuracy", "log_loss"), "score_proxy": ("mae", "coverage"), "term_gpa": ("mae", "coverage")}


def compare_frames(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    same_shape = a.shape == b.shape and list(a.columns) == list(b.columns)
    num = [c for c in a.columns if c in b.columns and pd.api.types.is_float_dtype(a[c])]
    diff = max((float(np.nanmax(np.abs(a[c].values - b[c].values))) for c in num if len(a) == len(b)), default=float("nan"))
    return {"identical": bool(same_shape and a.equals(b)), "same_shape": same_shape, "max_abs_float_diff": diff}


def test_metrics(ev: dict) -> dict:
    out: dict = {}
    for k, cp in ev["checkpoints"].items():
        for name, h in cp["heads"].items():
            sel = h.get("selected_model")
            t = h.get("models", {}).get(sel, {}).get("test", {})
            out[f"{name}_w{k}"] = {"selected": sel, "feature_set": h.get("feature_set"), "no_skill": h.get("no_skill"),
                                   **{m: t.get(m) for m in TEST_KEYS.get(name, ()) if m in t}}
    return out


def main(out_path: Path) -> None:
    root = ROOT / "artifacts" / "benchmarks" / f"phase5-retrain-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    report: dict = {"root": str(root), "datasets": {}}
    for ds in DATASETS:
        t0 = time.time()
        deployed = ROOT / "artifacts" / ds / (ROOT / "artifacts" / ds / "LATEST").read_text(encoding="utf-8").strip()
        new = train(ds, _settings_for(ds), out_root=root, log=lambda *a: None)
        r: dict = {"deployed": deployed.name, "retrained": new.name, "seconds": round(time.time() - t0, 1), "files": {}}
        for f in ("predictions.parquet", "term_predictions.parquet", "snapshots.parquet"):
            if (deployed / f).exists() and (new / f).exists():
                a, b = pd.read_parquet(deployed / f), pd.read_parquet(new / f)
                if f == "snapshots.parquet":  # the frozen snapshots also carry the (unused) assessment-detail columns
                    b = b[[c for c in b.columns if not c.startswith("asm_")]]
                r["files"][f] = compare_frames(a, b)
        ev_d = json.loads((deployed / "evaluation.json").read_text(encoding="utf-8"))
        ev_n = json.loads((new / "evaluation.json").read_text(encoding="utf-8"))
        r["test_deployed"], r["test_retrained"] = test_metrics(ev_d), test_metrics(ev_n)
        r["test_metrics_identical"] = r["test_deployed"] == r["test_retrained"]
        report["datasets"][ds] = r
        print(f"{ds}: {r['seconds']:.0f}s, predictions identical: {r['files'].get('predictions.parquet', {}).get('identical')}, "
              f"test metrics identical: {r['test_metrics_identical']}", flush=True)
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
