"""Exact literature replica on OULAD (Phase 2 of research/experiments/PLAN_BEAT_LITERATURE.md). COMPARISON ONLY.

Each published OULAD early-warning study is re-run with the tool's own risk model under that study's population,
cut-off, score timing and evaluation design (research/experiments/TARGETS.md):

  opus_cv             Oğul & Balcıoğlu 2026 (OPUS J. Soc. Res.): risk set = registered and not unregistered by the
                      cut-off; records with date <= day (14, 28, 42, 56); 5-fold student-grouped stratified CV, mean +/- SD.
  frontiers_pool      Wu, Jia & Pham 2026 (Front. Educ.): unregistered before day 28 excluded; records before day 28;
                      student-grouped 80/20 split, repeated over 10 seeds.
  frontiers_temporal  Same population and cut-off; train on 2013, test on all of 2014 (5 calibration-split seeds).
  leap                Lê, Abel & Laforge 2026 (arXiv preprint): all 32,593 enrolments, row-level stratified 80/20 split,
                      5 seeds. NOT a valid target (rows of one student on both sides, already-withdrawn students kept);
                      run only to measure how much that protocol inflates AUC.

Every design keeps a calibration part inside the training data (20%, grouped by student where the design is) for the
tool's calibrators and model selection, so no decision ever sees the test rows. Scores count from the submission day,
as in all three studies. Two feature policies: 'ours' (the deployed OULAD risk features: no protected attributes) and
'with_protected' (plus gender, region, IMD band, age band and disability, as the studies use them; benchmark only, the
tool never uses them).
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold, train_test_split

from . import paths
from .config import Settings
from .features import build_snapshots
from .metrics import binary_metrics
from .models.heads import RiskHead
from .models.prep import gbdt_backend
from .schema import DatasetBundle
from .splits import split_for

PROTECTED = ["gender", "region", "imd_band", "age_band", "disability"]
POLICIES = ("ours", "with_protected")
SCORED_MODELS = ("B1", "C1", "RF", "E1", "E2")


# ------------------------------------------------------------------ population rules (enrollments, cut-off) -> mask
def pop_opus(en: pd.DataFrame, c: float) -> pd.Series:
    """Registered by the cut-off and not unregistered by it (any final result). Missing registration = registered."""
    return ~(en.unregistration_day <= c) & ~(en.registration_day > c)


def pop_frontiers(en: pd.DataFrame, c: float) -> pd.Series:
    """Excludes enrolments unregistered on or before the cut-off (with c = 27: 'before day 28'); late registrants kept."""
    return ~(en.unregistration_day <= c)


def pop_all(en: pd.DataFrame, c: float) -> pd.Series:
    """Every enrolment, including students who had already withdrawn (the LEAP preprint's population)."""
    return pd.Series(True, index=en.index)


@dataclass(frozen=True)
class Target:
    value: float
    kind: str  # "test" or "cv-mean"
    note: str


@dataclass(frozen=True)
class Experiment:
    key: str
    label: str
    days: tuple[int, ...]
    cutoff_offset: int                     # cut-off day = day + offset (inclusive)
    population: Callable[[pd.DataFrame, float], pd.Series]
    design: str
    expected_rows: dict[int, int] = field(default_factory=dict)
    policies: tuple[str, ...] = POLICIES
    targets: dict[tuple[int, str], Target] = field(default_factory=dict)
    valid_target: bool = True


EXPERIMENTS = [
    Experiment("opus_cv", "Oğul & Balcıoğlu 2026 (OPUS): date <= day, 5-fold student-grouped CV", (14, 28, 42, 56), 0, pop_opus,
               "cv5", {14: 28061, 28: 27522, 42: 27012, 56: 26513},
               targets={(14, "with_protected"): Target(0.747, "cv-mean", "GB, grouped-CV mean (+/- 0.006), with demographics"),
                        (28, "with_protected"): Target(0.792, "cv-mean", "grouped-CV mean (+/- 0.008); held-out test 0.790"),
                        (28, "ours"): Target(0.778, "test", "held-out test with demographics excluded (closest to our policy)"),
                        (42, "with_protected"): Target(0.812, "cv-mean", "grouped-CV mean (+/- 0.004), with demographics"),
                        (56, "with_protected"): Target(0.835, "cv-mean", "grouped-CV mean (+/- 0.006), with demographics")}),
    Experiment("frontiers_pool", "Wu, Jia & Pham 2026 (Frontiers): before day 28, student-grouped 80/20, 10 seeds", (28,), -1,
               pop_frontiers, "repeat10", {28: 27553},
               targets={(28, "with_protected"): Target(0.7747, "test", "HistGB, all 22 features incl. protected attributes"),
                        (28, "ours"): Target(0.7504, "test", "HistGB, behaviour only (no background features at all)")}),
    Experiment("frontiers_temporal", "Wu, Jia & Pham 2026 (Frontiers): before day 28, train 2013 -> test 2014", (28,), -1,
               pop_frontiers, "by_year5", {28: 27553},
               targets={(28, "with_protected"): Target(0.7470, "test", "random forest, all features incl. protected attributes"),
                        (28, "ours"): Target(0.7090, "test", "HistGB, behaviour only")}),
    Experiment("leap", "Lê, Abel & Laforge 2026 (arXiv, NOT a valid target): all enrolments, row-level 80/20, 5 seeds", (28, 56), 0,
               pop_all, "rowsplit5", {28: 32593, 56: 32593}, policies=("ours",),
               targets={(28, "ours"): Target(0.8055, "test", "GBDT, mean of 5 seeds"),
                        (56, "ours"): Target(0.8602, "test", "GBDT, mean of 5 seeds")}, valid_target=False),
]


# ------------------------------------------------------------------ splits
def _grouped_holdout(rows: np.ndarray, groups: np.ndarray, frac: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    a, b = next(GroupShuffleSplit(n_splits=1, test_size=frac, random_state=seed).split(rows, groups=groups[rows]))
    return rows[a], rows[b]


def design_splits(E: pd.DataFrame, design: str, early_terms: list[str], seed: int = 42,
                  n: int | None = None, offset: int = 0) -> Iterator[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """(name, train rows, calibration rows, test rows) as positional indices into E.
    seed = the 5-fold design's fold seed; offset shifts every seed of the repeated designs (0 = the Phase 2 seeds)."""
    y = E.y_event_fw.values.astype(int)
    g = E.student_id.astype(str).values
    idx = np.arange(len(E))
    if design == "cv5":
        folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed).split(idx, y, g)
        for i, (dev, te) in enumerate(folds):
            if n is not None and i >= n:
                break
            tr, cal = _grouped_holdout(dev, g, 0.2, seed + i)
            yield f"fold{i}", tr, cal, te
    elif design == "repeat10":
        for s in range(offset, offset + (n or 10)):
            dev, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=s).split(idx, groups=g))
            tr, cal = _grouped_holdout(dev, g, 0.2, 1000 + s)
            yield f"seed{s}", tr, cal, te
    elif design == "by_year5":
        early = E.term_id.isin(early_terms).values
        dev, te = idx[early], idx[~early]
        for s in range(offset, offset + (n or 5)):
            tr, cal = _grouped_holdout(dev, g, 0.2, s)
            yield f"calseed{s}", tr, cal, te
    elif design == "rowsplit5":
        for s in range(offset, offset + (n or 5)):
            dev, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=s)
            tr, cal = train_test_split(dev, test_size=0.2, stratify=y[dev], random_state=100 + s)
            yield f"seed{s}", tr, cal, te
    else:
        raise ValueError(f"unknown design {design!r}")


# ------------------------------------------------------------------ fit and score one split
def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    yhat = (p >= 0.5).astype(int)
    return {"n": int(len(y)), "base_rate": float(y.mean()), "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)), "brier": float(np.mean((p - y) ** 2)),
            "accuracy": float(accuracy_score(y, yhat)), "f1": float(f1_score(y, yhat, zero_division=0))}


def _fit_one(E: pd.DataFrame, num: list[str], cat: list[str], tr: np.ndarray, cal: np.ndarray, settings: Settings,
             checkpoint: int) -> tuple[RiskHead, str, dict, bool]:
    from .training import RISK_MODELS, _eligible, _select
    T, C = E.iloc[tr], E.iloc[cal]
    yT, yC = T.y_event_fw.values.astype(int), C.y_event_fw.values.astype(int)
    head = RiskHead("replica", num, cat, gbdt_backend(settings.model.gbdt_backend), settings.model.seed, checkpoint,
                    monotone=settings.model.monotone_constraints).fit(T, yT, T.student_id, C, yC, settings.model.tuning,
                                                                      settings.model.calibration_method)
    cal_metrics = {m: binary_metrics(yC, head.predict_proba(C, m)) for m in RISK_MODELS if m == "B0" or head.is_calibrated(m)}
    elig = {m for m in cal_metrics if _eligible("risk", m, cal_metrics[m], head)}
    sel, _, no_skill = _select("risk", cal_metrics, elig)
    return head, sel, cal_metrics[sel], no_skill


def fit_and_score(E: pd.DataFrame, num: list[str] | list[tuple[str, list[str]]], cat: list[str], tr: np.ndarray, cal: np.ndarray,
                  te: np.ndarray, settings: Settings, checkpoint: int) -> dict:
    """`num` is one feature list, or a pool of (name, features) candidate sets: then each set is fitted and the tool's own
    rule (training.choose_feature_set) picks one on the calibration part, exactly as training does on the calibration term."""
    from .training import MARGIN, choose_feature_set
    pool = cast(list[tuple[str, list[str]]], num) if num and isinstance(num[0], tuple) else [("given", cast(list[str], num))]
    fits = {name: _fit_one(E, cols, cat, tr, cal, settings, checkpoint) for name, cols in pool}
    key = MARGIN["risk"][0]
    chosen = choose_feature_set("risk", [(n, float(f[2].get(key, np.nan)), f[3]) for n, f in fits.items()]) if len(fits) > 1 else next(iter(fits))
    head, sel, _, _ = fits[chosen]
    T, X = E.iloc[tr], E.iloc[te]
    yX = X.y_event_fw.values.astype(int)
    out = {m: _metrics(yX, head.predict_proba(X, m)) for m in SCORED_MODELS if head.is_calibrated(m)}
    p_sel = head.predict_proba(X, sel)
    out["selected"] = _metrics(yX, p_sel)
    overlap = float(pd.Series(X.student_id.astype(str)).isin(set(T.student_id.astype(str))).mean())
    return {"selected_model": sel, "feature_set": chosen, "models": out,
            "rows": {"train": len(tr), "calibration": len(cal), "test": len(te)}, "test_students_also_in_training": overlap,
            "_test_predictions": pd.DataFrame({"row": te, "student_id": X.student_id.astype(str).values, "y": yX, "p_selected": p_sel})}


POOLS = {"standard": ("standard",), "deployed": ("standard", "standard + weekly patterns"),
         "widened": ("standard", "standard + weekly patterns", "standard + assessment detail",
                     "standard + assessment detail + weekly patterns")}


def pool_sets(feature_cols: list[str], pool: str) -> list[tuple[str, list[str]]]:
    from .training import feature_sets
    return [(n, cols) for n, cols in feature_sets(feature_cols) if n in POOLS[pool]]


# ------------------------------------------------------------------ summary
def summarise(values: list[float], target: float | None) -> dict:
    v = np.asarray(values, float)
    mean, sd = float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0
    out: dict = {"mean": mean, "sd": sd, "min": float(v.min()), "max": float(v.max()), "n_splits": int(len(v))}
    lo = hi = mean
    if len(v) > 1:
        half = float(stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v)))
        lo, hi = mean - half, mean + half
        out["mean_ci95"] = [lo, hi]  # approximate: splits share rows
    if target is not None:
        out["target"] = target
        out["gap"] = mean - target
        out["verdict"] = "ahead" if lo > target else "behind" if hi < target else "tie"
    return out


def run(settings: Settings, bundle: DatasetBundle | None = None, experiments: list[Experiment] | None = None,
        n_splits: int | None = None, out_root: Path | None = None, log=print, pool: str = "standard",
        policies: tuple[str, ...] | None = None, fold_seed: int = 42, seed_offset: int = 0) -> Path:
    """pool: which candidate feature sets the tool's rule may choose from inside each split ('standard' reproduces Phase 2,
    'deployed' is the tool's own pool, 'widened' adds assessment detail). fold_seed / seed_offset: 42 / 0 are the Phase 2
    seeds; other values give fresh splits (Phase 5). Every split's test predictions are saved next to results.json."""
    t0 = time.time()
    out = (out_root or paths.ARTIFACT_DIR) / "benchmarks" / f"oulad-replica-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
    out.mkdir(parents=True, exist_ok=True)
    if bundle is None:
        from .adapters import oulad
        bundle = oulad.build_replica(max_day=60)
    bundle = dataclasses.replace(bundle, score_release_lag_days={},  # scores visible on submission, as in every study
                                 categorical_context=[c for c in PROTECTED if c in bundle.tables["enrollments"].columns])
    early_terms = list(split_for(bundle.tables["terms"], bundle.term_split, bundle.course_split).train)
    results: dict = {"created_at": datetime.now(UTC).isoformat(timespec="seconds"), "dataset": bundle.dataset_version,
                     "purpose": "exact replica of published OULAD early-warning protocols; comparison only",
                     "fold_seed": fold_seed, "seed_offset": seed_offset,
                     "feature_policies": {"ours": "deployed OULAD risk features, no protected attributes",
                                          "with_protected": "plus " + ", ".join(PROTECTED) + " (benchmark only)"},
                     "experiments": []}
    for ex in experiments or EXPERIMENTS:
        for day in ex.days:
            tk = time.time()
            cutoff = day + ex.cutoff_offset
            snap = build_snapshots(bundle, settings, max(1, day // 7), cutoff=cutoff, population=ex.population)
            E = snap.enrollment[snap.enrollment.y_event_fw.notna()].reset_index(drop=True)
            num = pool_sets(snap.feature_cols, pool)
            entry: dict = {"key": ex.key, "label": ex.label, "day": day, "cutoff_day": cutoff, "design": ex.design,
                           "valid_target": ex.valid_target, "rows": int(len(E)), "expected_rows": ex.expected_rows.get(day),
                           "event_rate": float(E.y_event_fw.mean()), "pool": pool, "policies": {}}
            for policy in [p for p in ex.policies if policies is None or p in policies]:
                cat = [c for c in snap.categorical_cols if policy == "with_protected" or c not in PROTECTED]
                splits = [fit_and_score(E, num, cat, tr, cal, te, settings, max(1, day // 7)) | {"split": name}
                          for name, tr, cal, te in design_splits(E, ex.design, early_terms, seed=fold_seed, n=n_splits,
                                                                 offset=seed_offset)]
                preds = pd.concat([s.pop("_test_predictions").assign(split=s["split"]) for s in splits], ignore_index=True)
                preds.to_parquet(out / f"predictions_{ex.key}_day{day}_{policy}.parquet", index=False)
                tgt = ex.targets.get((day, policy))
                entry["policies"][policy] = {
                    "categorical_features": cat, "splits": splits,
                    "selected_models": pd.Series([s["selected_model"] for s in splits]).value_counts().to_dict(),
                    "feature_sets": pd.Series([s["feature_set"] for s in splits]).value_counts().to_dict(),
                    "target": dataclasses.asdict(tgt) if tgt else None,
                    "summary": {m: {k: summarise([s["models"][m][k] for s in splits if m in s["models"]],
                                                 tgt.value if (tgt and k == "roc_auc") else None)
                                    for k in ("roc_auc", "pr_auc", "brier", "f1", "accuracy")}
                                for m in ("selected",) + SCORED_MODELS if all(m in s["models"] for s in splits)}}
            results["experiments"].append(entry)
            first = next(iter(entry["policies"].values()))
            sel = first["summary"]["selected"]["roc_auc"]
            log(f"[replica] {ex.key} day {day} (cut-off {cutoff}): rows {len(E)} (expected {entry['expected_rows']}), "
                f"{next(iter(entry['policies']))} selected ROC-AUC {sel['mean']:.4f} +/- {sel['sd']:.4f} [pool {pool}]  ({time.time() - tk:.0f}s)")
    results["seconds"] = round(time.time() - t0, 1)
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    (out / "RESULTS.md").write_text(report_markdown(results), encoding="utf-8")
    log(f"[replica] done in {time.time() - t0:.0f}s -> {out}")
    return out


def report_markdown(r: dict) -> str:
    def f(x, d=4):
        return "n/a" if x is None else f"{x:.{d}f}"
    pool = r["experiments"][0].get("pool", "standard") if r["experiments"] else "standard"
    L = [f"# OULAD literature replica ({r['created_at']}; feature pool: {pool})\n",
         "Comparison only. The tool's own model and rule, under each study's population, cut-off, score timing and evaluation design. "
         "Means are over the design's splits; the 95% interval of the mean is approximate because splits share rows. "
         "Verdict: ahead / behind only when that interval excludes the target, otherwise tie.\n",
         "## Headline: the model the tool's rule selects\n",
         "| Study (design) | Day (cut-off) | Rows (expected) | Features | Selected ROC-AUC mean +/- SD [95% CI of mean] | Range | Target (kind) | Gap | Verdict | PR-AUC | Brier | F1@0.5 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in r["experiments"]:
        for pol, p in e["policies"].items():
            s = p["summary"]["selected"]
            roc = s["roc_auc"]
            ci = roc.get("mean_ci95", [roc["mean"], roc["mean"]])
            tgt = p["target"]
            study = e["label"].split(":")[0] + ("" if e["valid_target"] else " (invalid target)")
            L.append(f"| {study} ({e['design']}) | {e['day']} ({e['cutoff_day']}) | {e['rows']:,} ({e['expected_rows'] or 'n/a'}) | {pol} | "
                     f"{f(roc['mean'])} +/- {f(roc['sd'])} [{f(ci[0])}, {f(ci[1])}] | {f(roc['min'])}-{f(roc['max'])} | "
                     f"{f(tgt['value']) + ' (' + tgt['kind'] + ')' if tgt else 'none'} | {f(roc.get('gap'))} | {roc.get('verdict', '')} | "
                     f"{f(s['pr_auc']['mean'])} | {f(s['brier']['mean'])} | {f(s['f1']['mean'])} |")
    L += ["\n## Every candidate (ROC-AUC mean +/- SD)\n", "| Study | Day | Features | Selected (counts) | Feature set (counts) | B1 | C1 | RF | E1 | E2 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for e in r["experiments"]:
        for pol, p in e["policies"].items():
            cells = []
            for m in SCORED_MODELS:
                s = p["summary"].get(m)
                cells.append(f"{f(s['roc_auc']['mean'])} +/- {f(s['roc_auc']['sd'], 3)}" if s else "n/a")
            L.append(f"| {e['key']} | {e['day']} | {pol} | {p['selected_models']} | {p.get('feature_sets', {})} | " + " | ".join(cells) + " |")
    L += ["\n## Targets used\n", "| Study | Day | Features | Value | Kind | Note |", "|---|---|---|---|---|---|"]
    for e in r["experiments"]:
        for pol, p in e["policies"].items():
            if p["target"]:
                t = p["target"]
                L.append(f"| {e['key']} | {e['day']} | {pol} | {t['value']} | {t['kind']} | {t['note']} |")
    return "\n".join(L) + "\n"
