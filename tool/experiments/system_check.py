"""Full system check (checks C2, C3, C5 and C6), for all four trained datasets.

* C2 artifacts: files present; held-out test metrics recomputed from predictions.parquet equal evaluation.json.
* C3 API: every endpoint, every week and term; counts that must add up; no NaN, Infinity or "undefined".
* C5 odd results: metrics that get worse as weeks pass, degenerate tiers, coverage far from nominal, KPI cards that do not
  apply to a dataset.
* C6 PDF reports: valid files, plain language.

The user's settings are never touched: each dataset runs from its own temporary settings copy.

    python experiments/system_check.py ../research/DEBUG_CHECKS.json
"""
from __future__ import annotations

import io
import json
import math
import re
import sys
import tempfile
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
from fastapi.testclient import TestClient  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402

from studentpred.api import create_app  # noqa: E402
from studentpred.metrics import ordinal_metrics  # noqa: E402
from studentpred.service import latest_artifact  # noqa: E402

DATASETS = ("synthetic", "oulad", "kuleuven", "sed")
TECHNICAL = re.compile(r"\b(B0|B1|C1|E1|E2|SHAP|TreeSHAP|calibrat\w*|log-odds|LightGBM|logistic)\b|\b[a-z]+_[a-z_]+\b")
HIGHER = {"roc_auc", "pr_auc", "qwk", "accuracy", "within_one"}
LOWER = {"brier", "log_loss", "mae"}
TOL = {"roc_auc": 0.01, "pr_auc": 0.01, "qwk": 0.01, "accuracy": 0.02, "within_one": 0.02, "brier": 0.005, "log_loss": 0.02,
       "mae": 0.02}  # mae tolerance is relative


class Log:
    def __init__(self) -> None:
        self.items: list[dict] = []

    def add(self, ds: str, area: str, kind: str, msg: str, **data) -> None:
        self.items.append({"dataset": ds, "area": area, "kind": kind, "message": msg, **({"data": data} if data else {})})
        print(f"  [{kind}] {area}: {msg}", flush=True)


def bad_values(obj, path="$") -> list[str]:
    """NaN/Infinity numbers, or strings that leak them ('nan%', 'undefined', 'Infinity')."""
    out = []
    if isinstance(obj, float) and not math.isfinite(obj):
        out.append(path)
    elif isinstance(obj, str) and (obj.strip() in ("nan", "NaN", "undefined", "Infinity", "None", "null")
                                   or re.search(r"(^|[\s(:=])-?(nan|NaN|Infinity|inf)(%|$|[\s),.;])", obj)):
        out.append(f"{path}={obj[:60]!r}")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out += bad_values(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj[:400]):
            out += bad_values(v, f"{path}[{i}]")
    return out


def pdf_text(pdf: bytes) -> str:
    raw = "".join(zlib.decompress(m.group(1)).decode("latin-1") for m in re.finditer(rb"stream\n(.*?)\nendstream", pdf, re.S))
    return " ".join(re.findall(r"\(((?:[^()\\]|\\.)*)\) Tj", raw))


# ------------------------------------------------------------------------------------------------ C2
def check_artifacts(ds: str, log: Log) -> dict:
    art = latest_artifact(ds)
    if art is None:
        log.add(ds, "artifacts", "BUG", "no trained artifact")
        return {}
    man = json.loads((art / "manifest.json").read_text(encoding="utf-8"))
    ev = json.loads((art / "evaluation.json").read_text(encoding="utf-8"))
    for f in ("MODEL_CARD.md", "predictions.parquet", "snapshots.parquet"):
        if not (art / f).exists():
            log.add(ds, "artifacts", "BUG", f"missing {f}")
    missing_heads = [h for h in man["heads"] if not (art / "heads" / f"{h}.joblib").exists()]
    if missing_heads:
        log.add(ds, "artifacts", "BUG", f"head files missing: {missing_heads[:5]}")
    preds = pd.read_parquet(art / "predictions.parquet")
    rule = man.get("grade_summary_rule", {}).get("rule", "argmax")
    mism = []
    per_week: dict = {}
    for k in man["checkpoints"]:
        cp = ev["checkpoints"][str(k)]["heads"]
        t = preds[(preds.split == "test") & (preds.checkpoint == k)]
        if "risk_fw" in cp and "risk_fw_p" in t.columns:
            h = cp["risk_fw"]
            ref = h["models"][h["selected_model"]]["test"]
            d = t[t.y_event_fw.notna() & t.risk_fw_p.notna()]
            if len(d) and 0 < d.y_event_fw.sum() < len(d):
                got = {"n": len(d), "roc_auc": roc_auc_score(d.y_event_fw, d.risk_fw_p), "pr_auc": average_precision_score(d.y_event_fw, d.risk_fw_p),
                       "brier": float(np.mean((d.risk_fw_p - d.y_event_fw) ** 2))}
                for m, v in got.items():
                    if ref.get(m) is not None and abs(float(ref[m]) - v) > (0.5 if m == "n" else 1e-6):
                        mism.append(f"risk W{k} {m}: stored {ref[m]} vs recomputed {v}")
        lc = [c for c in t.columns if c.startswith("letter_p_")]
        if "letter" in cp and lc:
            h = cp["letter"]
            ref = h["models"][h["selected_model"]]["test"]
            d = t[t.y_grade_index.notna() & t[lc].notna().all(axis=1)]
            if len(d) and ref.get("qwk") is not None:
                got = ordinal_metrics(d.y_grade_index.values.astype(int), d[lc].values, rule)
                for m in ("qwk", "accuracy", "within_one"):
                    if abs(float(ref[m]) - got[m]) > 1e-6:
                        mism.append(f"letter W{k} {m}: stored {ref[m]} vs recomputed {got[m]}")
                per_week.setdefault("most_common", {})[k] = float(np.bincount(d.y_grade_index.astype(int)).max() / len(d))
    if mism:
        log.add(ds, "artifacts", "BUG", f"{len(mism)} stored test metrics differ from the stored predictions", examples=mism[:6])
    else:
        log.add(ds, "artifacts", "OK", "files present; risk and grade test metrics recomputed from predictions.parquet match evaluation.json")
    return {"artifact": art.name, "manifest": man, "evaluation": ev, "preds": preds, **per_week}


# ------------------------------------------------------------------------------------------------ C5 (metrics over weeks)
def check_trends(ds: str, info: dict, nominal: float, log: Log) -> list[dict]:
    ev, man = info["evaluation"], info["manifest"]
    rows = []
    for head, metrics in (("risk_fw", ("roc_auc", "pr_auc", "brier", "calibration_slope")), ("letter", ("qwk", "accuracy", "within_one", "log_loss")),
                          ("score_proxy", ("mae", "coverage")), ("term_gpa", ("mae", "coverage"))):
        prev = None
        for k in man["checkpoints"]:
            h = ev["checkpoints"][str(k)]["heads"].get(head)
            if not h or h.get("no_skill"):
                prev = None
                continue
            sel = h["selected_model"]
            test = h["models"][sel].get("test", {})
            row = {"head": head, "week": k, "model": sel, **{m: test.get(m) for m in metrics}}
            rows.append(row)
            if prev is not None:
                for m in metrics:
                    a, b = prev.get(m), row.get(m)
                    if a is None or b is None or m in ("calibration_slope", "coverage"):
                        continue
                    worse = (b < a - TOL[m]) if m in HIGHER else (b > a * (1 + TOL[m]) if m == "mae" else b > a + TOL[m])
                    if worse:
                        why = (f"selected model changed {prev['model']} -> {sel}" if prev["model"] != sel else "same model")
                        log.add(ds, f"{head} over weeks", "ODD", f"{m} gets worse from week {prev['week']} to week {k}: {a:.3f} -> {b:.3f} ({why})",
                                head=head, metric=m, weeks=[prev["week"], k], values=[a, b], models=[prev["model"], sel])
            if head == "risk_fw" and test.get("calibration_slope") is not None and abs(test["calibration_slope"] - 1) > 0.3:
                log.add(ds, "risk calibration", "ODD", f"week {k}: calibration slope {test['calibration_slope']:.2f} on the test term (1 is ideal)")
            if head in ("score_proxy", "term_gpa") and test.get("coverage") is not None and abs(test["coverage"] - nominal) > 0.10:
                log.add(ds, f"{head} intervals", "ODD", f"week {k}: interval coverage {test['coverage']:.2f} vs nominal {nominal:.2f}")
            if head == "letter" and test.get("accuracy") is not None and info.get("most_common", {}).get(k) is not None:
                mc = info["most_common"][k]
                if test["accuracy"] < mc - 0.005:
                    log.add(ds, "letter exact hits", "ODD", f"week {k}: exact grade {test['accuracy']:.3f} is below always guessing the commonest grade ({mc:.3f})")
            prev = row
    return rows


# ------------------------------------------------------------------------------------------------ C3 + C6
def check_api(ds: str, settings_path: Path, info: dict, log: Log) -> dict:
    client = TestClient(create_app(settings_path=settings_path))
    out: dict = {"timings": {}}

    def call(method: str, path: str, **kw):
        t0 = time.time()
        r = getattr(client, method)(path, **kw)
        out["timings"][f"{method.upper()} {path}"] = max(out["timings"].get(f"{method.upper()} {path}", 0), round(time.time() - t0, 2))
        if r.status_code != 200:
            log.add(ds, "api", "BUG", f"{method.upper()} {path} -> {r.status_code}: {r.text[:200]}")
            return None
        if "json" in r.headers.get("content-type", ""):
            bad = bad_values(r.json())
            if bad:
                log.add(ds, "api", "BUG", f"{method.upper()} {path}: {len(bad)} NaN/undefined values", examples=bad[:5])
            return r.json()
        return r

    st = call("get", "/api/status")
    if not st or not st.get("model") or st["model"].get("disabled_reason"):
        log.add(ds, "api", "BUG", f"model not available: {st and st.get('model')}")
        return out
    flt = call("get", "/api/filters")
    for path in ("/api/evaluation", "/api/features", "/api/settings", "/api/model-card", "/api/batch/template"):
        call("get", path)
    tiers: dict = {}
    no_cw: list = []
    for term in [t["term_id"] for t in flt["terms"]]:
        for k in flt["checkpoints"]:
            c = call("post", "/api/cohort", json={"checkpoint": k, "term_id": term})
            if not c or c.get("empty"):
                continue
            rk = c.get("risk", {})
            if not rk.get("unsupported"):
                n = rk["n_scored"]
                if sum(rk["tier_counts"].values()) != n or sum(rk["histogram"]["counts"]) != n:
                    log.add(ds, "class view", "BUG", f"{term} W{k}: tier counts or histogram do not add up to {n}")
                flagged = rk["tier_counts"]["High - priority review"] + rk["tier_counts"]["Elevated"]
                tiers[(term, k)] = {"n": n, "high": rk["tier_counts"]["High - priority review"], "elevated": rk["tier_counts"]["Elevated"],
                                    "threshold": rk["elevated_threshold"], "share_flagged": flagged / n if n else None, "split": c["term_role"]}
                if any(not (0 <= r["probability"] <= 1) or r["tier"] != "High - priority review" for r in c.get("review_list", [])):
                    log.add(ds, "class view", "BUG", f"{term} W{k}: review list has an out-of-range probability or a non-High row")
            gr = c.get("grades", {})
            if not gr.get("unsupported") and sum(gr["observed_counts_retrospective"]) != gr["n_graded_retrospective"]:
                log.add(ds, "class view", "BUG", f"{term} W{k}: observed grade counts do not add up")
            md = c.get("missing_data", {})
            if k >= 4 and md.get("no_coursework_due_yet") == c["denominator"]:
                no_cw.append((term, k))
            for g in c.get("accuracy", {}).get("groups", []):
                for m in g.get("metrics", []):
                    if re.search(r"nan|inf", str(m.get("value")), re.I):
                        log.add(ds, "class view accuracy", "BUG", f"{term} W{k} {g['key']}: value {m['value']!r}")
        # one course, latest week
        if flt["courses"]:
            call("post", "/api/cohort", json={"checkpoint": flt["checkpoints"][-1], "term_id": term, "course_id": flt["courses"][0]})
    out["tiers"] = {f"{t}|W{k}": v for (t, k), v in tiers.items()}
    if no_cw:
        log.add(ds, "class view KPI", "MISLEADING", f"'No coursework due yet' counts every enrolment at {len(no_cw)} term-weeks "
                f"from week 4 on: this dataset has no coursework records")
    # students: three ordinary ones, a withdrawn one, a week-0 one
    preds = info["preds"]
    term = flt["default_term"]
    p = preds[preds.term_id == term]
    n_ck = p.groupby("enrollment_id").checkpoint.nunique()
    picks = list(dict.fromkeys(p.student_id.drop_duplicates().head(3).tolist()
                               + p[p.enrollment_id.isin(n_ck[n_ck < len(flt["checkpoints"])].index)].student_id.head(1).tolist()
                               + p[(p.checkpoint == 0) & p.insufficient_history.astype(bool)].student_id.head(1).tolist()))
    reports = 0
    for sid in picks:
        d = call("post", "/api/student", json={"student_id": sid, "term_id": term})
        if not d:
            continue
        for co in d["courses"]:
            for t in co["trajectory"]:
                rk = (t.get("prediction") or {}).get("outputs", {}).get("risk_fw", {})
                if rk.get("status") == "ok" and not (0 <= rk["probability"] <= 1):
                    log.add(ds, "student", "BUG", f"probability out of range for {sid}")
                if not t.get("advice", {}).get("actions") and rk.get("status") in ("ok", "insufficient_history", "no_signal"):
                    log.add(ds, "student", "BUG", f"no actions for {sid} W{t['checkpoint']}")
        r = call("post", "/api/student/report", json={"student_id": sid, "term_id": term})
        if r is not None:
            pdf = r.content
            text = pdf_text(pdf)
            tech = TECHNICAL.findall(text)
            if not pdf.startswith(b"%PDF") or not pdf.rstrip().endswith(b"%%EOF"):
                log.add(ds, "pdf report", "BUG", f"invalid PDF for {sid}")
            elif tech:
                log.add(ds, "pdf report", "BUG", f"technical terms in report for {sid}: {sorted(set(map(str, tech)))[:5]}")
            reports += 1
    out["students_checked"] = picks
    # batch round trip with stored snapshot rows (outcomes dropped)
    snaps = pd.read_parquet(ROOT / "artifacts" / ds / info["artifact"] / "snapshots.parquet")
    k = 8 if 8 in flt["checkpoints"] else flt["checkpoints"][-1]
    rows = snaps[(snaps.checkpoint == k) & (snaps.term_id == term)].head(20)
    csv = rows.drop(columns=[c for c in rows.columns if c.startswith(("y_", "asm_"))]).to_csv(index=False).encode()
    v = call("post", "/api/batch/validate", files={"file": ("check.csv", io.BytesIO(csv), "text/csv")})
    if v and v["report"]["ok"]:
        sc = call("post", "/api/batch/score", json={"token": v["token"]})
        if sc and sc["summary"]["rows"] != len(rows):
            log.add(ds, "batch", "BUG", f"scored {sc['summary']['rows']} of {len(rows)} rows")
        if sc:
            dl = call("post", "/api/batch/download", json={"token": sc["download_token"]})
            if dl is not None and len(pd.read_csv(io.StringIO(dl.text))) != len(rows):
                log.add(ds, "batch", "BUG", "download row count differs")
    elif v:
        log.add(ds, "batch", "BUG", f"stored snapshot rows fail validation: {v['report']['errors'][:3]}")
    log.add(ds, "api", "OK", f"{len(out['timings'])} endpoint paths called; {len(picks)} students; {reports} PDF reports; "
            f"slowest {max(out['timings'].values()):.1f}s")
    return out


def check_tiers(ds: str, tiers: dict, info: dict, log: Log) -> None:
    for key, t in tiers.items():
        term, wk = key.split("|W")
        k = int(wk)
        h = info["evaluation"]["checkpoints"][str(k)]["heads"].get("risk_fw", {})
        roc = h.get("models", {}).get(h.get("selected_model"), {}).get("test", {}).get("roc_auc") if h else None
        if t["share_flagged"] == 0 and (roc or 0) > 0.6:
            log.add(ds, "risk tiers", "MISLEADING", f"{term} W{k}: nobody flagged (cut-off {t['threshold']:.2f}) although the model ranks "
                    f"students well (test ROC-AUC {roc:.2f})")
        elif t["share_flagged"] is not None and t["share_flagged"] > 0.6:
            log.add(ds, "risk tiers", "ODD", f"{term} W{k}: {t['share_flagged']:.0%} of scored students are High or Elevated "
                    f"(cut-off {t['threshold']:.2f}), so the Elevated tier is not selective")


def main(out_path: Path) -> None:
    log = Log()
    report: dict = {"datasets": {}}
    base = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        for ds in DATASETS:
            print(f"== {ds}", flush=True)
            s = dict(base, active_dataset=ds, mode="sample" if ds == "synthetic" else "public")
            sp = Path(tmp) / f"settings_{ds}.json"
            sp.write_text(json.dumps(s), encoding="utf-8")
            info = check_artifacts(ds, log)
            if not info:
                continue
            trends = check_trends(ds, info, base["model"]["interval_coverage"], log)
            api = check_api(ds, sp, info, log)
            check_tiers(ds, api.get("tiers", {}), info, log)
            report["datasets"][ds] = {"artifact": info["artifact"], "trends": trends, "tiers": api.get("tiers"),
                                      "students_checked": api.get("students_checked"), "slowest_endpoints": sorted(
                                          api.get("timings", {}).items(), key=lambda x: -x[1])[:5]}
    report["findings"] = log.items
    kinds = pd.Series([x["kind"] for x in log.items]).value_counts().to_dict()
    report["summary"] = kinds
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("summary:", kinds)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
