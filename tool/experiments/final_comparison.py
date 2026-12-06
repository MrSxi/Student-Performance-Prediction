"""Before/after on the strict term-forward (or course-held-out) development test, paired on identical rows.

    python experiments/final_comparison.py <baseline LATEST_POINTERS.txt> ../research/experiments/FINAL_COMPARISON.md
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, cohen_kappa_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from studentpred.metrics import summarise_grades  # noqa: E402

EPS = 1e-6


def paired(df, fn, n=500, seed=0):
    rng = np.random.default_rng(seed)
    g = df.groupby("student_id").indices
    ids = np.array(list(g))
    v = [fn(df.iloc[np.concatenate([g[i] for i in rng.choice(ids, len(ids))])]) for _ in range(n)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def ll(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(pointers: Path, out: Path):
    base_v = dict(line.split() for line in pointers.read_text().splitlines() if line.strip())
    L = ["# Final before/after: strict evaluation (development test)\n",
         "Baseline = artifacts named in `Model/_rollback/.../LATEST_POINTERS.txt`; final = current LATEST. Same rows, same splits, same "
         "cut-offs. Differences are final minus baseline, with 95% paired student-cluster bootstrap intervals (500 resamples). These test "
         "terms were inspected during development (development test). SYNTHETIC is a pipeline check, not evidence.\n"]
    for ds, bv in base_v.items():
        nv = (ROOT / "artifacts" / ds / "LATEST").read_text().strip()
        B, N = ROOT / "artifacts" / ds / bv, ROOT / "artifacts" / ds / nv
        eb, en = (json.loads((p / "evaluation.json").read_text()) for p in (B, N))
        rule_n = json.loads((N / "manifest.json").read_text()).get("grade_summary_rule", {}).get("rule", "argmax")
        pb, pn = (pd.read_parquet(p / "predictions.parquet") for p in (B, N))
        m = pb[pb.split == "test"].merge(pn[pn.split == "test"], on=["enrollment_id", "checkpoint"], suffixes=("_b", "_n"))
        L.append(f"\n## {ds}: `{bv}` -> `{nv}` (grade summary rule: {rule_n})\n")
        L.append("| Week | Target | Model before -> after | Primary metric before -> after | Change [95% CI] | Trade-offs and guardrails |\n|---|---|---|---|---|---|")
        for k in sorted({int(x) for x in en["checkpoints"]}):
            g = m[m.checkpoint == k]
            hb, hn = eb["checkpoints"][str(k)]["heads"], en["checkpoints"][str(k)]["heads"]
            if "risk_fw" in hn and "risk_fw_p_n" in g:
                r = g[g.y_event_fw_b.notna() & g.risk_fw_p_b.notna() & g.risk_fw_p_n.notna()]
                if r.y_event_fw_b.nunique() == 2:
                    d = pd.DataFrame({"y": r.y_event_fw_b.values, "b": r.risk_fw_p_b.values, "n": r.risk_fw_p_n.values, "student_id": r.student_id_b.values})
                    a, b = average_precision_score(d.y, d.b), average_precision_score(d.y, d.n)
                    ci = paired(d, lambda x: average_precision_score(x.y, x.n) - average_precision_score(x.y, x.b)) if a != b else (0.0, 0.0)
                    L.append(f"| {k} | risk | {hb['risk_fw']['selected_model']} -> {hn['risk_fw']['selected_model']} | PR-AUC {a:.3f} -> {b:.3f} | "
                             f"{b - a:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | ROC-AUC {roc_auc_score(d.y, d.b):.3f} -> {roc_auc_score(d.y, d.n):.3f}; "
                             f"Brier {np.mean((d.b - d.y) ** 2):.4f} -> {np.mean((d.n - d.y) ** 2):.4f}; log loss {ll(d.y, d.b):.4f} -> {ll(d.y, d.n):.4f} |")
            lab_b = sorted([c for c in g.columns if c.startswith("letter_p_") and c.endswith("_b")], key=lambda c: int(c.split("_")[2]))
            if "letter" in hn and lab_b:
                lab_n = [c[:-2] + "_n" for c in lab_b]
                r = g[g.y_grade_index_b.notna()]
                r = r[r[lab_b].notna().all(axis=1) & r[lab_n].notna().all(axis=1)]
                if len(r) > 30:
                    y = r.y_grade_index_b.astype(int).values
                    K = len(lab_b)
                    Pb, Pn = r[lab_b].values, r[lab_n].values
                    gb, gn = summarise_grades(Pb, "argmax"), summarise_grades(Pn, rule_n)
                    q = lambda yy, pp: float(cohen_kappa_score(yy, pp, weights="quadratic", labels=list(range(K))))  # noqa: E731
                    d = pd.DataFrame({"y": y, "b": gb, "n": gn, "student_id": r.student_id_b.values})
                    a, b = q(d.y, d.b), q(d.y, d.n)
                    ci = paired(d, lambda x: q(x.y, x.n) - q(x.y, x.b)) if not np.array_equal(gb, gn) else (0.0, 0.0)
                    llb = float(-np.mean(np.log(np.clip(Pb[np.arange(len(y)), y], 1e-9, 1))))
                    lln = float(-np.mean(np.log(np.clip(Pn[np.arange(len(y)), y], 1e-9, 1))))
                    L.append(f"| {k} | grade | {hb['letter']['selected_model']} -> {hn['letter']['selected_model']} | QWK {a:.3f} -> {b:.3f} | "
                             f"{b - a:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | exact {np.mean(gb == y):.3f} -> {np.mean(gn == y):.3f}; within one "
                             f"{np.mean(np.abs(gb - y) <= 1):.3f} -> {np.mean(np.abs(gn - y) <= 1):.3f}; log loss {llb:.3f} -> {lln:.3f} |")
            if "score_proxy" in hn and "score_proxy_pt_n" in g:
                r = g[g.y_final_mark_b.notna() & g.score_proxy_pt_b.notna() & g.score_proxy_pt_n.notna()]
                if len(r):
                    d = pd.DataFrame({"y": r.y_final_mark_b.values, "b": r.score_proxy_pt_b.values, "n": r.score_proxy_pt_n.values, "student_id": r.student_id_b.values})
                    a, b = np.mean(np.abs(d.b - d.y)), np.mean(np.abs(d.n - d.y))
                    ci = paired(d, lambda x: np.mean(np.abs(x.n - x.y)) - np.mean(np.abs(x.b - x.y))) if a != b else (0.0, 0.0)
                    cov_b = np.mean((r.y_final_mark_b >= r.score_proxy_lo_b) & (r.y_final_mark_b <= r.score_proxy_hi_b))
                    cov_n = np.mean((r.y_final_mark_b >= r.score_proxy_lo_n) & (r.y_final_mark_b <= r.score_proxy_hi_n))
                    L.append(f"| {k} | mark | {hb['score_proxy']['selected_model']} -> {hn['score_proxy']['selected_model']} | MAE {a:.2f} -> {b:.2f} | "
                             f"{b - a:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | 80% interval coverage {cov_b:.2f} -> {cov_n:.2f} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
