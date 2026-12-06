"""Baseline report: every dataset x checkpoint x target of the current (LATEST) artifacts, test-term results of the
selected models with 95% student-cluster intervals, plus the unsupported targets.

    python experiments/baseline_report.py ../research/experiments/BASELINE.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "artifacts"
DATASETS = ["oulad", "kuleuven", "sed", "synthetic"]


def f(x, d=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{d}f}"


def ci(t, k, d=3):
    c = t.get("ci95", {}).get(k)
    return f" [{f(c[0], d)}, {f(c[1], d)}]" if c else ""


def risk_log_loss(art: Path, k: str) -> float | None:
    p = pd.read_parquet(art / "predictions.parquet", columns=["checkpoint", "split", "y_event_fw", "risk_fw_p"])
    d = p[(p.checkpoint == int(k)) & (p.split == "test") & p.y_event_fw.notna() & p.risk_fw_p.notna()]
    if not len(d):
        return None
    q = np.clip(d.risk_fw_p.values, 1e-6, 1 - 1e-6)
    y = d.y_event_fw.values
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def main(out: Path) -> None:
    L = ["# Baseline (current models before the research-driven experiments)\n",
         "Generated from the LATEST artifact of each dataset. Test numbers are on the held-out test term (or test courses for SED), "
         "selected model, with 95% student-cluster bootstrap intervals. These test terms were inspected during development, so they "
         "are a **development test**, not an untouched test. SYNTHETIC rows check the pipeline only.\n"]
    for ds in DATASETS:
        v = (ROOT / ds / "LATEST").read_text().strip()
        art = ROOT / ds / v
        man = json.loads((art / "manifest.json").read_text())
        ev = json.loads((art / "evaluation.json").read_text())
        L.append(f"\n## {ds} (`{v}`)\n")
        L.append(f"Split: {man['split']['description']}. Seed {man['seed']}, backend {man['gbdt_backend']}, monotone constraints "
                 f"{man.get('monotone_constraints')}, score release lags {man.get('score_release_lag_days') or 'none'}.\n")
        uns = [f"{t} ({s['reason']})" for t, s in man["targets"].items() if not s["supported"]]
        if uns:
            L.append("Not supported by this dataset (no metric is produced): " + "; ".join(uns) + "\n")
        L.append("| Week | Target | Selected | Features | Primary [95% CI] | Other test metrics |\n|---|---|---|---|---|---|")
        for k, ck in ev["checkpoints"].items():
            for h, he in ck["heads"].items():
                s = he["selected_model"]
                t = he["models"][s]["test"]
                ns = " (no skill: baseline shown)" if he.get("no_skill") else ""
                if he["kind"] == "risk":
                    ll = risk_log_loss(art, k) if h == "risk_fw" else None
                    prim = f"PR-AUC {f(t['pr_auc'])}{ci(t, 'pr_auc')}; ROC-AUC {f(t['roc_auc'])}{ci(t, 'roc_auc')}"
                    other = (f"base rate {f(t['base_rate'])}; Brier {f(t['brier'])}; log loss {f(ll)}; cal. slope {f(t.get('calibration_slope'), 2)}; "
                             f"ECE {f(t.get('ece'))}; precision/recall at capacity {f(t.get('precision_at_capacity'), 2)}/{f(t.get('recall_at_capacity'), 2)}")
                elif he["kind"] == "ordinal":
                    b0 = he["models"]["B0"]["test"]
                    prim = f"QWK {f(t['qwk'])}{ci(t, 'qwk')}"
                    other = (f"exact {f(t['accuracy'])}; within one {f(t['within_one'])}; log loss {f(t['log_loss'])} (grade mix {f(b0['log_loss'])}); "
                             f"macro-F1 {f(t['macro_f1'])}")
                else:
                    b0 = he["models"]["B0"]["test"]
                    prim = f"MAE {f(t['mae'])}{ci(t, 'mae')}"
                    other = (f"RMSE {f(t['rmse'])}; baseline MAE {f(b0['mae'])}; R2 {f(t.get('r2'))}; "
                             f"coverage {f(t.get('coverage'), 2)}, width {f(t.get('mean_width'), 2)}")
                L.append(f"| {k} | {h} | {s}{ns} | {he.get('feature_set', 'standard')} | {prim} | {other} |")
            for h, why in ck.get("skipped_heads", {}).items():
                L.append(f"| {k} | {h} | not trained | | {why} | |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
