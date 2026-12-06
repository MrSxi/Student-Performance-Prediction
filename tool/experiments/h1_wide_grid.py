"""H1: a wider C1 search space. Retrains each dataset with the pre-registered wide grid (a superset of the current
3 settings), keeping every head's feature set exactly as in the baseline artifact, and writes the variant artifacts
to a scratch folder. The decision uses calibration-term metrics only (see compare step below).

    python experiments/h1_wide_grid.py <scratch dir> oulad kuleuven sed synthetic
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studentpred import training  # noqa: E402
from studentpred.cli import _settings_for  # noqa: E402
from studentpred.features import RICH_FEATURES  # noqa: E402
from studentpred.models import heads  # noqa: E402

# Pre-registered (EXPERIMENT_PLAN.md, H1). Index 1 stays the old default, used when tuning is off or data are tiny.
WIDE_GRID = [
    {"n_estimators": 150, "num_leaves": 7, "learning_rate": 0.05, "min_child_samples": 40},
    {"n_estimators": 300, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 40},
    {"n_estimators": 500, "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 60},
    {"n_estimators": 100, "num_leaves": 3, "learning_rate": 0.1, "min_child_samples": 80},
    {"n_estimators": 200, "num_leaves": 3, "learning_rate": 0.05, "min_child_samples": 160},
    {"n_estimators": 300, "num_leaves": 7, "learning_rate": 0.03, "min_child_samples": 80},
    {"n_estimators": 200, "num_leaves": 15, "learning_rate": 0.05, "min_child_samples": 160},
    {"n_estimators": 800, "num_leaves": 31, "learning_rate": 0.03, "min_child_samples": 20},
    {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.05, "min_child_samples": 40},
    {"n_estimators": 800, "num_leaves": 63, "learning_rate": 0.03, "min_child_samples": 100},
]
KIND_HEAD = {"risk": "risk_fw", "ordinal": "letter", "regression": "score_proxy"}


def run(dataset: str, scratch: Path) -> Path:
    base = ROOT / "artifacts" / dataset / (ROOT / "artifacts" / dataset / "LATEST").read_text().strip()
    ev = json.loads((base / "evaluation.json").read_text())
    feature_set = {(h, int(k)): he.get("feature_set", "standard") for k, ck in ev["checkpoints"].items() for h, he in ck["heads"].items()}

    def same_features(kind, num, k, fit):  # replaces training._choose_features: reuse the baseline's choice, fit once
        rich = feature_set.get((KIND_HEAD[kind], k), "standard").endswith("patterns")
        use = num if rich else [f for f in num if f not in RICH_FEATURES]
        e, s, h = fit(use)
        e["feature_set"] = "standard + weekly patterns" if rich else "standard"
        return e, s, h

    heads.GBDT_GRID[:] = WIDE_GRID  # _tune_gbdt reads this list
    training._choose_features = same_features
    t0 = time.time()
    out = training.train(dataset, _settings_for(dataset), out_root=scratch, log=lambda *a: None, bootstrap=0)
    (out / "h1_meta.json").write_text(json.dumps({"baseline": base.name, "grid": WIDE_GRID, "seconds": round(time.time() - t0, 1)}, indent=2))
    print(f"{dataset}: {out.name} in {time.time() - t0:.0f}s (baseline {base.name})", flush=True)
    return out


if __name__ == "__main__":
    scratch = Path(sys.argv[1])
    for ds in sys.argv[2:]:
        run(ds, scratch)
