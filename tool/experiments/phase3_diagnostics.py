"""Phase 3 diagnostics (research/experiments/PHASE3_PLAN.md). Development data only: calibration parts of the OPUS 5-fold
design and a 2013B -> 2013J shift; never a test fold, never 2014.

    python experiments/phase3_diagnostics.py ../research/experiments/PHASE3_DIAGNOSTICS.json
"""
from __future__ import annotations

import dataclasses
import json
import sys
import time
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
from studentpred.models.heads import RiskHead  # noqa: E402
from studentpred.models.prep import GBDT_GRID, TabularPrep, gbdt_backend, make_gbdt  # noqa: E402
from studentpred.replica import PROTECTED, design_splits, pop_frontiers, pop_opus  # noqa: E402

DAILY = ["vle_first_day", "vle_active_days_pre", "vle_clicks_last3d", "vle_active_last7", "vle_longest_gap",
         "vle_streak_end", "vle_n_types", "vle_clicks_per_active_day"]
ASM = ["asm_n_submitted_all", "asm_n_not_yet_due", "asm_mean_score_all", "asm_first_score", "asm_days_early_mean",
       "asm_cma_mean", "asm_tma_mean", "asm_banked"]


# ------------------------------------------------------------------ diagnostic features (cut-off c inclusive)
def daily_features(act: pd.DataFrame, eids: pd.Series, c: int) -> pd.DataFrame:
    a = act[(act.day <= c) & act.enrollment_id.isin(set(eids))]
    clicks = a[~a.subtype.str.startswith("_")]
    days = a[a.subtype == "_active_days"][["enrollment_id", "day"]]
    out = pd.DataFrame(index=pd.Index(eids.values, name="enrollment_id"))
    out["vle_first_day"] = days.groupby("enrollment_id").day.min()
    out["vle_active_days_pre"] = days[days.day < 0].groupby("enrollment_id").size()
    out["vle_clicks_last3d"] = clicks[clicks.day >= c - 2].groupby("enrollment_id").value.sum()
    out["vle_active_last7"] = days[days.day >= c - 6].groupby("enrollment_id").size()
    out["vle_n_types"] = clicks.groupby("enrollment_id").subtype.nunique()
    term_clicks = clicks[clicks.day >= 0].groupby("enrollment_id").value.sum()
    term_days = days[days.day >= 0]
    n_term_days = term_days.groupby("enrollment_id").size()
    out["vle_clicks_per_active_day"] = term_clicks / n_term_days
    # longest gap without activity in [0, c] (edges count), and active streak ending at c
    gap, streak = {}, {}
    for eid, d in term_days.groupby("enrollment_id").day:
        v = np.sort(d.values.astype(int))
        edges = np.concatenate([[-1], v, [c + 1]])
        gap[eid] = int(np.max(np.diff(edges)) - 1)
        s = 0
        while s < len(v) and v[len(v) - 1 - s] == c - s:
            s += 1
        streak[eid] = s
    out["vle_longest_gap"] = pd.Series(gap)
    out["vle_streak_end"] = pd.Series(streak)
    for col in ("vle_active_days_pre", "vle_clicks_last3d", "vle_active_last7", "vle_n_types", "vle_streak_end"):
        out[col] = out[col].fillna(0.0)
    out["vle_longest_gap"] = out.vle_longest_gap.fillna(c + 1)  # no term activity at all
    return out.reset_index()


def assessment_features(res: pd.DataFrame, ass: pd.DataFrame, eids: pd.Series, c: int) -> pd.DataFrame:
    a = ass[~ass.is_final_exam.astype(bool)][["assessment_id", "kind", "due_day"]]
    r = res[res.enrollment_id.isin(set(eids)) & (res.submitted_day <= c)].merge(a, on="assessment_id")
    out = pd.DataFrame(index=pd.Index(eids.values, name="enrollment_id"))
    g = r.groupby("enrollment_id")
    out["asm_n_submitted_all"] = g.size()
    out["asm_n_not_yet_due"] = r[r.due_day > c].groupby("enrollment_id").size()
    out["asm_mean_score_all"] = g.score.mean()
    out["asm_first_score"] = r.sort_values(["enrollment_id", "due_day"]).groupby("enrollment_id").score.first()
    out["asm_days_early_mean"] = (r.due_day - r.submitted_day).groupby(r.enrollment_id).mean()
    out["asm_cma_mean"] = r[r.kind == "CMA"].groupby("enrollment_id").score.mean()
    out["asm_tma_mean"] = r[r.kind == "TMA"].groupby("enrollment_id").score.mean()
    out["asm_banked"] = r.groupby("enrollment_id").is_banked.max()
    for col in ("asm_n_submitted_all", "asm_n_not_yet_due", "asm_banked"):
        out[col] = out[col].fillna(0.0)
    return out.reset_index()


def leakage_check(b, E: pd.DataFrame, c: int) -> None:
    """Every diagnostic feature must be unchanged when all rows after the cut-off are deleted from the raw tables."""
    act, res, ass = b.tables["activity"], b.tables["assessment_results"], b.tables["assessments"]
    full = daily_features(act, E.enrollment_id, c).merge(assessment_features(res, ass, E.enrollment_id, c), on="enrollment_id")
    cut = daily_features(act[act.day <= c], E.enrollment_id, c).merge(
        assessment_features(res[res.submitted_day <= c], ass, E.enrollment_id, c), on="enrollment_id")
    pd.testing.assert_frame_equal(full, cut)
    # and changing every post-cut-off value must not move anything
    act2 = act.copy()
    act2.loc[act2.day > c, "value"] = 99999.0
    res2 = res.copy()
    res2.loc[res2.submitted_day > c, "score"] = 0.0
    moved = daily_features(act2, E.enrollment_id, c).merge(assessment_features(res2, ass, E.enrollment_id, c), on="enrollment_id")
    pd.testing.assert_frame_equal(full, moved)


# ------------------------------------------------------------------ fitting
def fit_dev(E, num, cat, tr, cal, s, k):
    T, C = E.iloc[tr], E.iloc[cal]
    yT, yC = T.y_event_fw.values.astype(int), C.y_event_fw.values.astype(int)
    head = RiskHead("d", num, cat, gbdt_backend(s.model.gbdt_backend), s.model.seed, k, monotone=s.model.monotone_constraints).fit(
        T, yT, T.student_id, C, yC, "none", s.model.calibration_method)
    out = {"B1": roc_auc_score(yC, head.raw(C, "B1")), "C1": roc_auc_score(yC, head.raw(C, "C1")),
           "RF": roc_auc_score(yC, head.raw(C, "RF"))}
    for m in ("E1", "E2"):
        if head.is_calibrated(m):
            out[m] = roc_auc_score(yC, head.predict_proba(C, m))
    return {m: float(v) for m, v in out.items()}


def per_module(E, num, cat, tr, cal, s):
    """D4: pooled vs per-module LightGBM (same settings), scored on the calibration part."""
    T, C = E.iloc[tr], E.iloc[cal]
    prep = TabularPrep(num, cat).fit(T)
    pooled = make_gbdt("binary", "lightgbm", s.model.seed, GBDT_GRID[1], balanced=True).fit(prep.tree(T), T.y_event_fw.astype(int))
    p_pool = pooled.predict_proba(prep.tree(C))[:, 1]
    p_mod = np.zeros(len(C))
    for mod, idx in C.groupby("course_id").indices.items():
        Tm = T[T.course_id == mod]
        if Tm.y_event_fw.nunique() < 2 or len(Tm) < 200:
            p_mod[idx] = p_pool[idx]
            continue
        pm = TabularPrep(num, [c for c in cat if c != "course_id"]).fit(Tm)
        mdl = make_gbdt("binary", "lightgbm", s.model.seed, GBDT_GRID[1], balanced=True).fit(pm.tree(Tm), Tm.y_event_fw.astype(int))
        p_mod[idx] = mdl.predict_proba(pm.tree(C.iloc[idx]))[:, 1]
    y = C.y_event_fw.values.astype(int)
    within = [roc_auc_score(y[i], p_pool[i]) for _, i in C.groupby("course_id").indices.items() if len(np.unique(y[i])) == 2]
    return {"pooled": float(roc_auc_score(y, p_pool)), "per_module": float(roc_auc_score(y, p_mod)),
            "within_module_mean_pooled": float(np.mean(within))}


def main(out_path: Path):
    t0 = time.time()
    s = _settings_for("oulad")
    b = dataclasses.replace(oulad.build_replica(max_day=60), score_release_lag_days={}, categorical_context=PROTECTED)
    res: dict = {"plan": "research/experiments/PHASE3_PLAN.md", "data": "development only (calibration parts; 2013B->2013J)", "opus": {}, "drift": {}}
    for day in (14, 28, 56):
        snap = build_snapshots(b, s, max(1, day // 7), cutoff=day, population=pop_opus)
        E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
        leakage_check(b, E, day)
        E = E.merge(daily_features(b.tables["activity"], E.enrollment_id, day), on="enrollment_id", how="left").merge(
            assessment_features(b.tables["assessment_results"], b.tables["assessments"], E.enrollment_id, day), on="enrollment_id", how="left")
        base = [f for f in snap.feature_cols if f not in RICH_FEATURES]
        cat0 = [c for c in snap.categorical_cols if c not in PROTECTED]
        variants = {"base": (base, cat0), "D1 +protected": (base, cat0 + PROTECTED), "D2a +rich": (base + list(RICH_FEATURES), cat0),
                    "D2b +daily": (base + DAILY, cat0), "D3 +assessment": (base + ASM, cat0),
                    "D-all": (base + list(RICH_FEATURES) + DAILY + ASM, cat0)}
        folds = []
        for name, tr, cal, _te in design_splits(E, "cv5", []):  # the test fold (_te) is never used
            row = {"fold": name, "variants": {v: fit_dev(E, n, c, tr, cal, s, max(1, day // 7)) for v, (n, c) in variants.items()}}
            row["D4"] = per_module(E, base, cat0, tr, cal, s)
            folds.append(row)
            print(f"day {day} {name} done ({time.time() - t0:.0f}s)", flush=True)
        summ = {}
        for v in variants:
            if v == "base":
                continue
            summ[v] = {}
            for m in ("B1", "C1", "E1", "E2"):
                d = np.array([f["variants"][v][m] - f["variants"]["base"][m] for f in folds if m in f["variants"][v] and m in f["variants"]["base"]])
                summ[v][m] = {"mean_delta": float(d.mean()), "sd": float(d.std(ddof=1)), "folds_up": int((d > 0).sum()), "n": int(len(d))}
        base_lvl = {m: float(np.mean([f["variants"]["base"][m] for f in folds if m in f["variants"]["base"]])) for m in ("B1", "C1", "RF", "E1", "E2")}
        d4 = {k: float(np.mean([f["D4"][k] for f in folds])) for k in ("pooled", "per_module", "within_module_mean_pooled")}
        res["opus"][str(day)] = {"rows": int(len(E)), "base_dev_auc": base_lvl, "deltas": summ, "D4": d4, "folds": folds}
    # D5: drift inside 2013 (train 2013B -> validate 2013J), Frontiers population, cut-off 27
    snap = build_snapshots(b, s, 4, cutoff=27, population=pop_frontiers)
    E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
    E = E.merge(daily_features(b.tables["activity"], E.enrollment_id, 27), on="enrollment_id", how="left").merge(
        assessment_features(b.tables["assessment_results"], b.tables["assessments"], E.enrollment_id, 27), on="enrollment_id", how="left")
    base = [f for f in snap.feature_cols if f not in RICH_FEATURES]
    cat0 = [c for c in snap.categorical_cols if c not in PROTECTED]
    tr = np.where(E.term_id.eq("2013B"))[0]
    val = np.where(E.term_id.eq("2013J"))[0]
    for v, (n, c) in {"base": (base, cat0), "D2b +daily": (base + DAILY, cat0), "D3 +assessment": (base + ASM, cat0),
                      "D-all": (base + list(RICH_FEATURES) + DAILY + ASM, cat0)}.items():
        res["drift"][v] = fit_dev(E, n, c, tr, val, s, 4)  # 2013J doubles as calibration part: same optimism for every model
    res["seconds"] = round(time.time() - t0, 1)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out_path}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
