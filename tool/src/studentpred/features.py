"""As-of checkpoint snapshots.

For checkpoint week k (cut-off day c = 7k-1, or -1 for week 0) a feature may use only records
whose day is <= the offering's effective cut-off min(c, exam_start_day - 1). Additional rules:
* Final exams are never used, at any checkpoint, and nothing from the final-exam period is used either
  (offerings.exam_start_day), so "week 16" means "all coursework, before the exam".
* An item counts as submitted if it is due and submitted on or before the cut-off. Its SCORE is visible
  only once released: released_day if recorded, otherwise submitted_day + the dataset's release lag for
  that assessment kind (marking turnaround). Submitted-but-unmarked items are "pending", not missing.
* Prior-history and course-history statistics use only terms whose results were available before
  the current term started (term_order <= current - bundle_lag); never the current or later terms.
* Week 0 uses prior records, admission data, registration context and course history only.
  Pre-term LMS activity is excluded at week 0 unless calendar.week0_include_preterm_activity is set.
* Population at checkpoint k: registered on or before c and not withdrawn on or before c.

Labels (prefixed y_) are attached for training/evaluation only and are never feature columns. Where a
dataset declares a withdrawal deadline, a withdrawal recorded after it cannot be the "W after the
checkpoint" event the tool describes, so those rows get no risk label (counted, not silently relabelled).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Settings
from .schema import DatasetBundle, FeatureInfo, outcome_flags
from .timeline import cutoff_day, effective_cutoff

KEY_COLS = ["dataset_id", "checkpoint", "enrollment_id", "student_id", "offering_id", "course_id", "term_id", "term_order"]
TERM_KEY_COLS = ["dataset_id", "checkpoint", "student_id", "term_id", "term_order"]

# Richer weekly features (27 Oct 2026). Training keeps them for a head only when they beat the standard features by the
# selection margin on the calibration term (training._choose_features).
RICH_FEATURES = ("lms_last1w", "lms_days_since_active", "lms_inactive_weeks_end", "lms_week_slope", "lms_week_cv", "lms_total_rel",
                 "lms_last1w_pct", "cw_frac_late", "cw_days_since_submit", "cw_score_on_due_pct")
# Assessment detail (Phase 4, 5 Nov 2026): every submission made by the cut-off, whatever its due date, plus per-kind scores.
# Like the weekly patterns it is a candidate set that training keeps only when it beats the standard set on calibration data.
ASM_PREFIX = "asm_"
ASM_FEATURES = ("asm_n_submitted_all", "asm_n_not_yet_due", "asm_mean_score_all", "asm_first_score", "asm_days_early_mean",
                "asm_banked")
MAX_ASM_KINDS = 5


def asm_kinds(bundle: DatasetBundle) -> list[str]:
    """Non-exam assessment kinds of the dataset (at most MAX_ASM_KINDS, most frequent first), for per-kind score features."""
    ass = bundle.table("assessments")
    if not len(ass):
        return []
    k = ass[~ass.is_final_exam.astype(bool)].kind.astype(str).value_counts()
    return [str(x) for x in k.index[:MAX_ASM_KINDS]]


def asm_kind_feature(kind: str) -> str:
    return ASM_PREFIX + "mean_" + "".join(ch if ch.isalnum() else "_" for ch in kind.lower())

# term-order lag before an earlier term's final results can be used (OULAD presentations overlap in time)
PRIOR_LAG = {"oulad": 2}


@dataclass
class SnapshotSet:
    dataset_id: str
    checkpoint: int
    cutoff: int
    enrollment: pd.DataFrame
    student_term: pd.DataFrame | None
    feature_cols: list[str]
    categorical_cols: list[str]
    term_feature_cols: list[str] = field(default_factory=list)
    late_withdrawals_unlabelled: int = 0


def _base_features() -> list[FeatureInfo]:
    return [
        FeatureInfo("prior_n_courses", "Courses taken in earlier terms whose results were available before this term.", "prior"),
        FeatureInfo("prior_fail_rate", "Share of earlier-term courses failed.", "prior"),
        FeatureInfo("prior_withdraw_rate", "Share of earlier-term courses withdrawn.", "prior"),
        FeatureInfo("prior_grade_frac", "Mean earlier-term grade position on the outcome scale (0 = lowest, 1 = highest).", "prior"),
        FeatureInfo("prior_cgpa", "Cumulative GPA from earlier terms (true-GPA datasets only).", "prior"),
        FeatureInfo("prior_credits", "Credits completed in earlier terms (true-GPA datasets only).", "prior"),
        FeatureInfo("admission_score", "Admission score, 0-100 (if supplied).", "prior"),
        FeatureInfo("course_hist_event_rate", "Course's earlier-term rate of fail or withdrawal (smoothed).", "course"),
        FeatureInfo("course_hist_grade_frac", "Course's earlier-term mean grade position (smoothed).", "course"),
        FeatureInfo("credits", "Course credits (if supplied).", "course"),
        FeatureInfo("n_cw_items_total", "Coursework items scheduled in the course (known at the start).", "course"),
        FeatureInfo("term_load", "Courses the student is enrolled in this term at the cut-off.", "context"),
        FeatureInfo("registration_day", "Day of registration relative to the first teaching day.", "context"),
        FeatureInfo("elapsed_frac", "Share of the course length elapsed at the cut-off.", "context"),
        FeatureInfo("cw_frac_assessed", "Share of total coursework weight already due by the cut-off.", "coursework"),
        FeatureInfo("cw_n_due", "Coursework items due by the cut-off.", "coursework"),
        FeatureInfo("cw_n_missing", "Coursework items due but not submitted by the cut-off.", "coursework", True),
        FeatureInfo("cw_n_pending", "Coursework items submitted by the cut-off whose score was not yet released (being marked).", "coursework", True),
        FeatureInfo("cw_score_mean", "Weighted mean of coursework scores released by the cut-off (0-100).", "coursework", True),
        FeatureInfo("cw_score_on_due", "Weighted coursework score over due items with a known result: released scores, and missing items "
                                       "counted as 0; items still being marked are left out (0-100).", "coursework", True),
        FeatureInfo("cw_score_min", "Lowest released coursework score so far.", "coursework", True),
        FeatureInfo("cw_score_last", "Most recent released coursework score.", "coursework", True),
        FeatureInfo("cw_lateness_mean", "Mean days between due date and submission (negative = early).", "coursework", True),
        FeatureInfo("att_rate", "Attendance rate over sessions held up to the cut-off.", "attendance", True),
        FeatureInfo("att_rate_last2w", "Attendance rate over the last two weeks before the cut-off.", "attendance", True),
        FeatureInfo("lms_total", "LMS actions from the first teaching day to the cut-off.", "lms", True),
        FeatureInfo("lms_preterm", "LMS actions before the first teaching day.", "lms", True),
        FeatureInfo("lms_last2w", "LMS actions in the last two weeks before the cut-off.", "lms", True),
        FeatureInfo("lms_per_week", "Mean LMS actions per elapsed teaching week.", "lms", True),
        FeatureInfo("lms_trend", "Last-two-week activity relative to the student's own weekly average.", "lms", True),
        FeatureInfo("lms_active_week_frac", "Share of elapsed teaching weeks with any LMS activity.", "lms", True),
        FeatureInfo("lms_active_days", "Days with LMS activity up to the cut-off (if recorded).", "lms", True),
        FeatureInfo("lms_total_pct", "Percentile of LMS actions among classmates in the same course offering at the cut-off (0-1).", "lms", True),
        FeatureInfo("lms_last2w_pct", "Percentile of last-two-week LMS actions among classmates in the same offering (0-1).", "lms", True),
        # richer weekly patterns (27 Oct 2026)
        FeatureInfo("lms_last1w", "LMS actions in the last week before the cut-off.", "lms", True),
        FeatureInfo("lms_days_since_active", "Days from the last LMS activity to the cut-off (where only weekly totals are stored, to the end "
                                             "of the last active week). Empty if there was no activity at all.", "lms", True),
        FeatureInfo("lms_inactive_weeks_end", "Elapsed teaching weeks at the end with no LMS activity (0 = active in the latest week).", "lms", True),
        FeatureInfo("lms_week_slope", "Trend of weekly LMS actions over the elapsed weeks, relative to the student's own weekly mean "
                                      "(positive = rising).", "lms", True),
        FeatureInfo("lms_week_cv", "How uneven weekly LMS activity is (standard deviation / mean over elapsed weeks).", "lms", True),
        FeatureInfo("lms_total_rel", "LMS actions relative to the median classmate in the same offering ((actions + 1) / (median + 1)).", "lms", True),
        FeatureInfo("lms_last1w_pct", "Percentile of last-week LMS actions among classmates in the same offering (0-1).", "lms", True),
        FeatureInfo("cw_frac_late", "Share of submitted coursework items handed in after the due date.", "coursework", True),
        FeatureInfo("cw_days_since_submit", "Days from the most recent coursework submission to the cut-off. Empty if nothing was submitted.",
                    "coursework", True),
        FeatureInfo("cw_score_on_due_pct", "Percentile of cw_score_on_due among classmates in the same offering (0-1).", "coursework", True),
        # assessment detail (5 Nov 2026): every submission by the cut-off, including items handed in before they were due
        FeatureInfo("asm_n_submitted_all", "Coursework submissions made by the cut-off, whatever their due date.", "coursework", True),
        FeatureInfo("asm_n_not_yet_due", "Coursework handed in by the cut-off for items not yet due (early submissions).", "coursework", True),
        FeatureInfo("asm_mean_score_all", "Mean released score over all coursework submitted by the cut-off (0-100).", "coursework", True),
        FeatureInfo("asm_first_score", "Released score of the earliest-due coursework item submitted by the cut-off.", "coursework", True),
        FeatureInfo("asm_days_early_mean", "Mean days between submission and due date over submissions by the cut-off (positive = early).",
                    "coursework", True),
        FeatureInfo("asm_banked", "Whether any submission by the cut-off is a result carried over (banked) from an earlier attempt.",
                    "coursework"),
    ]


def feature_dictionary(bundle: DatasetBundle) -> list[FeatureInfo]:
    feats = _base_features() + list(bundle.context_features)
    feats += [FeatureInfo(f"lms_{st}", f"LMS actions of type '{st}' up to the cut-off.", "lms", True)
              for st in bundle.activity_subtypes if not st.startswith("_")]
    feats += [FeatureInfo(asm_kind_feature(k), f"Mean released score of '{k}' assessments submitted by the cut-off (0-100).",
                          "coursework", True) for k in asm_kinds(bundle)]
    feats.append(FeatureInfo("course_id", "Course code (categorical).", "course"))
    feats += [FeatureInfo(c, f"Course {c} (categorical, known at registration).", "course") for c in bundle.categorical_context]
    return feats


def _prior_history(en: pd.DataFrame, bundle: DatasetBundle, lag: int) -> pd.DataFrame:
    """Per (student, term_order): stats over that student's terms with order <= current - lag."""
    k = max(1, len(bundle.outcome_scale.labels) - 1)
    per = en.assign(_n=1, _f=en.fail.astype(float), _w=en.withdrawn.astype(float),
                    _gf=(en.grade_index / k), _g=en.graded.astype(float))
    per["_gf"] = per["_gf"].fillna(0.0)
    agg = per.groupby(["student_id", "term_order"])[["_n", "_f", "_w", "_gf", "_g"]].sum().reset_index()
    tr = bundle.table("term_records")
    if len(tr):
        tr = tr.merge(bundle.tables["terms"][["term_id", "term_order"]], on="term_id")
        tr = tr[tr.term_gpa.notna() & (tr.credits > 0)]
        tq = tr.assign(_qp=tr.term_gpa * tr.credits, _cr=tr.credits).groupby(["student_id", "term_order"])[["_qp", "_cr"]].sum().reset_index()
        agg = agg.merge(tq, on=["student_id", "term_order"], how="outer").fillna(0.0)
    else:
        agg["_qp"] = 0.0
        agg["_cr"] = 0.0
    targets = en[["student_id", "term_order"]].drop_duplicates()
    # cumulative over terms with order <= t - lag, done with a sorted merge_asof
    agg = agg.sort_values("term_order")
    cum = agg.copy()
    cum[["_n", "_f", "_w", "_gf", "_g", "_qp", "_cr"]] = cum.groupby("student_id")[["_n", "_f", "_w", "_gf", "_g", "_qp", "_cr"]].cumsum()
    q = targets.assign(lookup=targets.term_order - lag).sort_values("lookup")
    cum = cum.rename(columns={"term_order": "lookup"}).sort_values("lookup")
    m = pd.merge_asof(q, cum, on="lookup", by="student_id", direction="backward")
    out = pd.DataFrame({"student_id": m["student_id"], "term_order": m["term_order"]})
    n = m["_n"].fillna(0)
    out["prior_n_courses"] = n
    out["prior_fail_rate"] = np.where(n > 0, m["_f"] / n.replace(0, np.nan), np.nan)
    out["prior_withdraw_rate"] = np.where(n > 0, m["_w"] / n.replace(0, np.nan), np.nan)
    g = m["_g"].fillna(0)
    out["prior_grade_frac"] = np.where(g > 0, m["_gf"] / g.replace(0, np.nan), np.nan)
    cr = m["_cr"].fillna(0)
    out["prior_cgpa"] = np.where(cr > 0, m["_qp"] / cr.replace(0, np.nan), np.nan)
    out["prior_credits"] = np.where(cr > 0, cr, np.nan) if len(tr) else np.nan
    return out


def _course_history(en: pd.DataFrame, bundle: DatasetBundle, lag: int, smoothing: float = 20.0) -> pd.DataFrame:
    k = max(1, len(bundle.outcome_scale.labels) - 1)
    per = en.assign(_n=1.0, _e=(en.fail | en.withdrawn).astype(float), _g=en.graded.astype(float),
                    _gf=(en.grade_index / k).fillna(0.0))
    agg = per.groupby(["course_id", "term_order"])[["_n", "_e", "_g", "_gf"]].sum().reset_index().sort_values("term_order")
    glob = per.groupby("term_order")[["_n", "_e", "_g", "_gf"]].sum().sort_index().cumsum()
    cum = agg.copy()
    cum[["_n", "_e", "_g", "_gf"]] = cum.groupby("course_id")[["_n", "_e", "_g", "_gf"]].cumsum()
    targets = en[["course_id", "term_order"]].drop_duplicates()
    q = targets.assign(lookup=targets.term_order - lag).sort_values("lookup")
    m = pd.merge_asof(q, cum.rename(columns={"term_order": "lookup"}).sort_values("lookup"), on="lookup", by="course_id",
                      direction="backward")
    gq = pd.merge_asof(q[["course_id", "term_order", "lookup"]].sort_values("lookup"),
                       glob.reset_index().rename(columns={"term_order": "lookup", "_n": "g_n", "_e": "g_e", "_g": "g_g", "_gf": "g_gf"}),
                       on="lookup", direction="backward")
    m = m.merge(gq[["course_id", "term_order", "g_n", "g_e", "g_g", "g_gf"]], on=["course_id", "term_order"])
    grate = m["g_e"] / m["g_n"].replace(0, np.nan)
    gfrac = m["g_gf"] / m["g_g"].replace(0, np.nan)
    n = m["_n"].fillna(0)
    out = pd.DataFrame({"course_id": m["course_id"], "term_order": m["term_order"], "course_hist_n": n})
    out["course_hist_event_rate"] = np.where(m["g_n"] > 0, (m["_e"].fillna(0) + smoothing * grate) / (n + smoothing), np.nan)
    gg = m["_g"].fillna(0)
    out["course_hist_grade_frac"] = np.where(m["g_g"] > 0, (m["_gf"].fillna(0) + smoothing * gfrac) / (gg + smoothing), np.nan)
    return out


def release_days(results: pd.DataFrame, assessments: pd.DataFrame, lags: dict[str, float]) -> pd.Series:
    """Day each score became visible: released_day when recorded, else submitted_day + the release lag for the
    assessment's kind (lags["default"] for kinds not listed, 0 if no default)."""
    kind = results.assessment_id.map(assessments.set_index("assessment_id").kind) if len(assessments) else pd.Series("", index=results.index)
    lag = kind.map(lambda k: lags.get(str(k), lags.get("default", 0.0))).astype(float)
    rel = results.submitted_day + lag.values
    if "released_day" in results.columns:
        rel = results.released_day.where(results.released_day.notna(), rel)
    return rel.astype(float)


def _coursework(pop: pd.DataFrame, bundle: DatasetBundle) -> pd.DataFrame:
    """Coursework features at each enrollment's effective cut-off (pop.cutoff_eff, constant within an offering)."""
    ass = bundle.table("assessments")
    cols = ["cw_frac_assessed", "cw_n_due", "cw_n_missing", "cw_n_pending", "cw_score_mean", "cw_score_on_due", "cw_score_min",
            "cw_score_last", "cw_lateness_mean", "n_cw_items_total", "cw_frac_late", "cw_days_since_submit"]
    if not len(ass):
        return pd.DataFrame({"enrollment_id": pop.enrollment_id, **{k: np.nan for k in cols}})
    ocut = pop.groupby("offering_id").cutoff_eff.first()
    cw = ass[~ass.is_final_exam.astype(bool)].copy()
    tot = cw.groupby("offering_id").agg(tot_w=("weight", "sum"), n_cw_items_total=("assessment_id", "size"))
    cw["cut"] = cw.offering_id.map(ocut)
    due = cw[cw.due_day <= cw.cut]
    due_off = due.groupby("offering_id").agg(due_w=("weight", "sum"), cw_n_due=("assessment_id", "size"))
    out = pop[["enrollment_id", "offering_id"]].merge(tot, on="offering_id", how="left").merge(due_off, on="offering_id", how="left")
    out["cw_n_due"] = out.cw_n_due.fillna(0)
    out["due_w"] = out.due_w.fillna(0)
    out["cw_frac_assessed"] = np.where(out.tot_w > 0, out.due_w / out.tot_w,
                                       np.where(out.n_cw_items_total > 0, out.cw_n_due / out.n_cw_items_total, np.nan))
    res = bundle.table("assessment_results")
    r = res[res.enrollment_id.isin(set(pop.enrollment_id))]
    r = r.assign(_rel=release_days(r, ass, bundle.score_release_lag_days)).merge(
        due[["assessment_id", "due_day", "weight", "cut"]], on="assessment_id")
    r = r[r.submitted_day <= r.cut]  # submitted on time for this checkpoint (the score may still be pending)
    vis = r[(r._rel <= r.cut) & r.score.notna()]
    agg_cols = ["n_sub", "w_sub", "late_mean", "n_vis", "w_vis", "sum_ws", "mean_s", "cw_score_min", "cw_score_last", "frac_late", "last_sub"]
    if len(r):
        gs = r.groupby("enrollment_id")
        agg = pd.DataFrame({"n_sub": gs.size(), "w_sub": gs.weight.sum(), "late_mean": (r.submitted_day - r.due_day).groupby(r.enrollment_id).mean(),
                            "frac_late": (r.submitted_day > r.due_day).groupby(r.enrollment_id).mean(),
                            "last_sub": gs.submitted_day.max()})
        if len(vis):
            v = vis.assign(_ws=vis.weight * vis.score)
            gv = v.groupby("enrollment_id")
            agg = agg.join(pd.DataFrame({"n_vis": gv.size(), "w_vis": gv.weight.sum(), "sum_ws": gv._ws.sum(), "mean_s": gv.score.mean(),
                                         "cw_score_min": gv.score.min(),
                                         "cw_score_last": v.sort_values(["enrollment_id", "due_day"]).groupby("enrollment_id").score.last()}))
        agg = agg.reindex(columns=agg_cols)
    else:
        agg = pd.DataFrame({c_: pd.Series(dtype=float) for c_ in agg_cols})
    out = out.merge(agg, left_on="enrollment_id", right_index=True, how="left")
    for c_ in ("n_sub", "w_sub", "n_vis", "w_vis", "sum_ws"):
        out[c_] = out[c_].fillna(0.0)
    out["cw_n_missing"] = (out.cw_n_due - out.n_sub).clip(lower=0)
    out["cw_n_pending"] = (out.n_sub - out.n_vis).clip(lower=0)
    out["cw_score_mean"] = np.where(out.w_vis > 0, out.sum_ws / out.w_vis.replace(0, np.nan), out.mean_s)
    # Over due items with a known result: released scores, plus missing items counted as 0. Pending items are unknown,
    # so they leave both numerator and denominator. Weights are used when the due items carry weight, otherwise counts.
    w_missing = (out.due_w - out.w_sub).clip(lower=0)
    denom_w = out.w_vis + w_missing
    denom_n = out.n_vis + out.cw_n_missing
    out["cw_score_on_due"] = np.where(out.due_w > 0, out.sum_ws / denom_w.replace(0, np.nan),
                                      np.where(denom_n > 0, out.mean_s.fillna(0) * out.n_vis / denom_n.replace(0, np.nan), np.nan))
    out["cw_lateness_mean"] = out.late_mean
    out["cw_frac_late"] = out.frac_late
    out["cw_days_since_submit"] = out.offering_id.map(ocut).values - out.last_sub
    for col in ["cw_score_mean", "cw_score_on_due", "cw_score_min", "cw_score_last", "cw_lateness_mean", "cw_frac_late"]:
        out.loc[out.cw_n_due == 0, col] = np.nan
    return out[["enrollment_id"] + cols]


def _assessment_detail(pop: pd.DataFrame, bundle: DatasetBundle) -> pd.DataFrame:
    """Every non-exam submission made by each enrollment's cut-off, whatever its due date (items handed in early count).
    Scores count only once released (released_day, or submitted_day + the release lag for that kind)."""
    kinds = asm_kinds(bundle)
    cols = list(ASM_FEATURES) + [asm_kind_feature(k) for k in kinds]
    out = pd.DataFrame({"enrollment_id": pop.enrollment_id.values})
    for col in cols:
        out[col] = np.nan
    ass, res = bundle.table("assessments"), bundle.table("assessment_results")
    if not len(ass) or not len(res):
        return out
    cut = pop.set_index("enrollment_id").cutoff_eff
    a = ass[~ass.is_final_exam.astype(bool)][["assessment_id", "kind", "due_day"]]
    r = res[res.enrollment_id.isin(cut.index)]
    r = r.assign(_rel=release_days(r, ass, bundle.score_release_lag_days)).merge(a, on="assessment_id")
    r = r.assign(_cut=r.enrollment_id.map(cut).values)
    r = r[r.submitted_day <= r._cut]  # submitted by the cut-off
    vis = r[(r._rel <= r._cut) & r.score.notna()]  # and its score already released
    idx = out.enrollment_id
    out["asm_n_submitted_all"] = idx.map(r.groupby("enrollment_id").size()).fillna(0.0).values
    out["asm_n_not_yet_due"] = idx.map(r[r.due_day > r._cut].groupby("enrollment_id").size()).fillna(0.0).values
    out["asm_mean_score_all"] = idx.map(vis.groupby("enrollment_id").score.mean()).values
    out["asm_first_score"] = idx.map(vis.sort_values(["enrollment_id", "due_day"]).groupby("enrollment_id").score.first()).values
    out["asm_days_early_mean"] = idx.map((r.due_day - r.submitted_day).groupby(r.enrollment_id).mean()).values
    if "is_banked" in r.columns:
        out["asm_banked"] = idx.map(r.groupby("enrollment_id").is_banked.max()).fillna(0.0).values
    for k in kinds:
        out[asm_kind_feature(k)] = idx.map(vis[vis.kind.astype(str) == k].groupby("enrollment_id").score.mean()).values
    return out


def _activity(pop: pd.DataFrame, bundle: DatasetBundle, k: int, include_preterm: bool) -> pd.DataFrame:
    """LMS and attendance features up to each enrollment's effective cut-off (pop.cutoff_eff)."""
    act = bundle.table("activity")
    cut = pop.set_index("enrollment_id").cutoff_eff
    out = pd.DataFrame({"enrollment_id": pop.enrollment_id.values})
    lms_cols = ["lms_total", "lms_preterm", "lms_last2w", "lms_per_week", "lms_trend", "lms_active_week_frac", "lms_active_days",
                "lms_last1w", "lms_days_since_active", "lms_inactive_weeks_end", "lms_week_slope", "lms_week_cv"]
    sub_cols = [f"lms_{st}" for st in bundle.activity_subtypes if not st.startswith("_")]
    for col in lms_cols + sub_cols + ["att_rate", "att_rate_last2w"]:
        out[col] = np.nan
    if not len(act):
        return out
    a = act[act.enrollment_id.isin(cut.index)]
    a = a.assign(_cut=a.enrollment_id.map(cut).values)
    a = a[a.day <= a._cut]
    lms = a[a.channel == "lms"]
    if k == 0:
        if include_preterm:
            pre = lms[(lms.day < 0) & ~lms.subtype.str.startswith("_")].groupby("enrollment_id").value.sum()
            out["lms_preterm"] = out.enrollment_id.map(pre).fillna(0.0)
        return out
    # teaching weeks elapsed at each enrollment's cut-off (13 for a course whose exam period starts in week 14)
    weeks_elapsed = ((out.enrollment_id.map(cut) + 1) / 7.0).clip(lower=1.0).values
    clicks = lms[~lms.subtype.str.startswith("_")]
    term = clicks[clicks.day >= 0]
    tot = term.groupby("enrollment_id").value.sum()
    pre = clicks[clicks.day < 0].groupby("enrollment_id").value.sum()
    last = term[term.day >= term._cut - 13].groupby("enrollment_id").value.sum()
    weeks = term.assign(_wk=(term.day // 7)).groupby("enrollment_id")._wk.nunique()
    out["lms_total"] = out.enrollment_id.map(tot).fillna(0.0)
    out["lms_preterm"] = out.enrollment_id.map(pre).fillna(0.0)
    out["lms_last2w"] = out.enrollment_id.map(last).fillna(0.0)
    out["lms_per_week"] = out.lms_total / weeks_elapsed
    avg2 = out.lms_total / weeks_elapsed * np.minimum(2.0, weeks_elapsed)
    out["lms_trend"] = np.where(avg2 > 0, out.lms_last2w / avg2.replace(0, np.nan), np.nan)
    out["lms_active_week_frac"] = out.enrollment_id.map(weeks).fillna(0.0) / weeks_elapsed
    out = out.join(_weekly_patterns(clicks, out.enrollment_id.map(cut).values), on="enrollment_id")
    for col in ("lms_last1w", "lms_days_since_active", "lms_inactive_weeks_end", "lms_week_slope", "lms_week_cv"):
        out[col] = out.pop(f"_{col}")
    # no clicks at all: nothing last week, and every elapsed week was inactive
    out["lms_last1w"] = out.lms_last1w.fillna(0.0)
    out["lms_inactive_weeks_end"] = out.lms_inactive_weeks_end.fillna(pd.Series(np.floor((out.enrollment_id.map(cut).values + 1) / 7), index=out.index))
    ad = lms[(lms.subtype == "_active_days") & (lms.day >= 0)]
    if len(ad):
        out["lms_active_days"] = out.enrollment_id.map(ad.groupby("enrollment_id").value.sum()).fillna(0.0)
    if sub_cols:
        piv = term.pivot_table(index="enrollment_id", columns="subtype", values="value", aggfunc="sum")
        for st in bundle.activity_subtypes:
            if st.startswith("_"):
                continue
            out[f"lms_{st}"] = out.enrollment_id.map(piv[st]).fillna(0.0) if st in piv.columns else 0.0
    att = a[(a.channel == "attendance") & (a.day >= 0)]
    if len(att):
        p = att[att.subtype == "present"].groupby("enrollment_id").value.sum()
        s = att[att.subtype == "scheduled"].groupby("enrollment_id").value.sum()
        att2 = att[att.day >= att._cut - 13]
        p2 = att2[att2.subtype == "present"].groupby("enrollment_id").value.sum()
        s2 = att2[att2.subtype == "scheduled"].groupby("enrollment_id").value.sum()
        out["att_rate"] = out.enrollment_id.map(p / s.replace(0, np.nan))
        out["att_rate_last2w"] = out.enrollment_id.map(p2 / s2.replace(0, np.nan))
    return out


def _weekly_patterns(clicks: pd.DataFrame, cuts: np.ndarray) -> pd.DataFrame:
    """Weekly click pattern per enrollment up to its cut-off (clicks already filtered to day <= cut-off). Weeks are
    teaching weeks 0, 1, ... (day // 7) up to the last complete week at the cut-off. Returns columns prefixed with _."""
    names = ["_lms_last1w", "_lms_days_since_active", "_lms_inactive_weeks_end", "_lms_week_slope", "_lms_week_cv"]
    if not len(clicks):
        return pd.DataFrame(columns=names)
    c = clicks[clicks.value > 0]
    last_any = c.groupby("enrollment_id").day.max()  # pre-term activity counts for recency
    term = c[c.day >= 0]
    cut_by = term.groupby("enrollment_id")._cut.first()
    last1 = term[term.day >= term._cut - 6].groupby("enrollment_id").value.sum()
    wk = term.assign(_wk=(term.day // 7).astype(int)).groupby(["enrollment_id", "_wk"]).value.sum()
    rows = {}
    for eid, s in wk.groupby(level=0):
        n_w = int((cut_by[eid] + 1) // 7)  # complete teaching weeks at the cut-off
        if n_w < 1:
            continue
        v = np.zeros(n_w)
        for (_, w), val in s.items():
            if 0 <= w < n_w:
                v[w] = val
        active = np.flatnonzero(v > 0)
        trailing = n_w - 1 - active[-1] if len(active) else n_w
        mean = v.mean()
        slope = float(np.polyfit(np.arange(n_w), v, 1)[0] / (mean + 1.0)) if n_w >= 2 else np.nan
        rows[eid] = (trailing, slope, float(v.std() / mean) if mean > 0 else np.nan)
    pat = pd.DataFrame.from_dict(rows, orient="index", columns=["_lms_inactive_weeks_end", "_lms_week_slope", "_lms_week_cv"])
    out = pd.DataFrame(index=pd.Index(np.unique(clicks.enrollment_id), name="enrollment_id"))
    out["_lms_last1w"] = last1
    out["_lms_days_since_active"] = clicks.groupby("enrollment_id")._cut.first() - last_any
    out = out.join(pat)
    return out[names]


def has_individual_history(df: pd.DataFrame, context_cols: list[str]) -> pd.Series:
    """True where a row carries any individual (non-course) information: prior record, admission score or a
    registration context field. Week-0 rows without it get a labelled course baseline, not a prediction."""
    n = len(df)
    get = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df.columns else pd.Series(np.nan, index=df.index)  # noqa: E731
    out = get("prior_cgpa").notna() | get("admission_score").notna() | (get("prior_n_courses").fillna(0) > 0)
    for c in context_cols:
        if c in df.columns:
            out |= df[c].notna() & (df[c].astype(str).str.strip() != "")
    return out if n else pd.Series(dtype=bool)


PopulationRule = Callable[[pd.DataFrame, float], pd.Series]


def build_snapshots(bundle: DatasetBundle, settings: Settings, checkpoint: int, cutoff: int | None = None,
                    population: PopulationRule | None = None) -> SnapshotSet:
    """`cutoff` (inclusive day) and `population` (enrollments, cut-off -> bool mask) override the checkpoint's
    week-end cut-off and the default risk set; both exist for the literature replica (studentpred.replica) and
    are never used by training or the dashboard."""
    c = cutoff_day(checkpoint) if cutoff is None else int(cutoff)
    lag = PRIOR_LAG.get(bundle.dataset_id, 1)
    en = bundle.tables["enrollments"].copy()
    off = bundle.tables["offerings"]
    terms = bundle.tables["terms"]
    off_cols = ["offering_id", "course_id", "term_id", "length_days"] + [x for x in ("credits", "exam_start_day") if x in off.columns]
    en = en.merge(off[off_cols], on="offering_id").merge(terms[["term_id", "term_order"]], on="term_id")
    if "exam_start_day" not in en.columns:
        en["exam_start_day"] = np.nan
    en = en.join(outcome_flags(en, bundle.outcome_scale))
    prior = _prior_history(en, bundle, lag)
    hist = _course_history(en, bundle, lag)

    in_pop = population(en, c) if population is not None else (en.registration_day <= c) & ~(en.withdrawal_day <= c)
    pop = en[in_pop.values].copy()
    pop = pop.merge(prior, on=["student_id", "term_order"], how="left").merge(hist, on=["course_id", "term_order"], how="left")
    st = bundle.tables["students"]
    if "admission_score" in st.columns:
        pop = pop.merge(st[["student_id", "admission_score"]], on="student_id", how="left")
    else:
        pop["admission_score"] = np.nan
    pop["term_load"] = pop.groupby(["student_id", "term_id"]).enrollment_id.transform("size").astype(float)
    # evidence stops at the checkpoint, and never reaches into the offering's final-exam period
    pop["cutoff_eff"] = [effective_cutoff(c, x) for x in pop.exam_start_day.values]
    pop["elapsed_frac"] = np.clip((pop.cutoff_eff + 1) / pop.length_days.replace(0, np.nan), 0, 1) if checkpoint > 0 else 0.0
    if "credits" not in pop.columns:
        pop["credits"] = np.nan
    pop = pop.merge(_coursework(pop, bundle), on="enrollment_id", how="left")
    pop = pop.merge(_assessment_detail(pop, bundle), on="enrollment_id", how="left")
    pop = pop.merge(_activity(pop, bundle, checkpoint, settings.calendar.week0_include_preterm_activity),
                    on="enrollment_id", how="left")
    # Relative activity: percentile among classmates enrolled in the same offering at this cut-off. Uses only
    # peers' records up to the same cut-off, so it is available at prediction time; it is robust to logging
    # volumes that change between years or platforms.
    for col in ("lms_total", "lms_last2w", "lms_last1w", "cw_score_on_due"):
        pop[f"{col}_pct"] = pop.groupby("offering_id")[col].rank(pct=True) if pop[col].notna().any() else np.nan
    if pop.lms_total.notna().any():
        med = pop.groupby("offering_id").lms_total.transform("median")
        pop["lms_total_rel"] = (pop.lms_total + 1.0) / (med + 1.0)
    else:
        pop["lms_total_rel"] = np.nan

    # labels (never features)
    pop["y_event_fw"] = (pop.fail | pop.withdrawn).astype(float)
    # an unknown outcome (empty label) is neither an event nor a success: leave it unlabelled
    pop.loc[~(pop.fail | pop.withdrawn | pop.graded), "y_event_fw"] = np.nan
    late_w = pd.Series(False, index=pop.index)
    if bundle.withdrawal_deadline_week is not None:
        # a W after the declared deadline is not the event the tool describes; leave it unlabelled rather than
        # calling it a success or a failure
        late_w = pop.withdrawn & (pop.withdrawal_day > cutoff_day(bundle.withdrawal_deadline_week))
        pop.loc[late_w, "y_event_fw"] = np.nan
    pop["y_withdrawn"] = pop.withdrawn.astype(float)
    pop["y_grade_index"] = pop.grade_index
    pop["y_final_mark"] = pop.final_mark if "final_mark" in pop.columns else np.nan

    ctx = [f.name for f in bundle.context_features]
    feats = [f.name for f in _base_features() if f.name in pop.columns] + [x for x in ctx if x in pop.columns]
    feats += [f"lms_{s}" for s in bundle.activity_subtypes if not s.startswith("_") and f"lms_{s}" in pop.columns]
    feats += [asm_kind_feature(k) for k in asm_kinds(bundle) if asm_kind_feature(k) in pop.columns]
    pop["insufficient_history"] = (checkpoint == 0) & ~has_individual_history(pop, ctx)
    pop["dataset_id"] = bundle.dataset_id
    pop["checkpoint"] = checkpoint
    pop["course_id"] = pop.course_id.astype(str)
    # course-level categorical context known at registration (e.g. SED faculty); never a student attribute
    cats = ["course_id"] + [c for c in bundle.categorical_context if c in pop.columns]
    for cat in cats[1:]:
        pop[cat] = pop[cat].astype(str)
    keep = KEY_COLS + feats + cats[1:] + ["insufficient_history", "y_event_fw", "y_withdrawn", "y_grade_index", "y_final_mark"]
    enrollment = pop[keep].reset_index(drop=True)

    student_term = None
    term_feats: list[str] = []
    if bundle.targets["term_gpa"].supported and len(bundle.table("term_records")):
        student_term, term_feats = aggregate_student_term(enrollment, bundle, en, c)
    return SnapshotSet(bundle.dataset_id, checkpoint, c, enrollment, student_term, feats, cats, term_feats,
                       late_withdrawals_unlabelled=int(late_w.sum()))


TERM_MEAN_COLS = ["cw_score_on_due", "cw_score_mean", "cw_frac_assessed", "att_rate", "att_rate_last2w", "lms_per_week",
                  "lms_active_week_frac", "course_hist_grade_frac", "course_hist_event_rate"]


def aggregate_student_term(enrollment: pd.DataFrame, bundle: DatasetBundle | None, all_enrollments: pd.DataFrame | None,
                           c: int) -> tuple[pd.DataFrame, list[str]]:
    """Student-term rows for the GPA heads (credit-weighted means of the enrollment snapshot)."""
    e = enrollment.copy()
    e["_w"] = e["credits"].fillna(1.0) if "credits" in e.columns else 1.0
    rows = []
    for (sid, tid), g in e.groupby(["student_id", "term_id"], sort=False):
        w = g._w.values
        r = {"dataset_id": g.dataset_id.iat[0], "checkpoint": g.checkpoint.iat[0], "student_id": sid, "term_id": tid,
             "term_order": g.term_order.iat[0], "n_courses": float(len(g)), "credits_load": float(w.sum()),
             "prior_cgpa": g.prior_cgpa.iat[0], "prior_credits": g.prior_credits.iat[0],
             "prior_fail_rate": g.prior_fail_rate.iat[0], "admission_score": g.admission_score.iat[0],
             "cw_score_on_due_min": g.cw_score_on_due.min(), "cw_n_missing_sum": g.cw_n_missing.sum(min_count=1),
             "insufficient_history": bool(g.insufficient_history.all())}
        for col in TERM_MEAN_COLS:
            if col in g.columns:
                v = g[col].values.astype(float)
                ok = ~np.isnan(v)
                r[col] = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
        rows.append(r)
    st = pd.DataFrame(rows)
    if all_enrollments is not None and len(st):
        wd = all_enrollments[(all_enrollments.withdrawal_day <= c)].groupby(["student_id", "term_id"]).size().rename("n_withdrawn_to_date")
        st = st.merge(wd.reset_index(), on=["student_id", "term_id"], how="left")
        st["n_withdrawn_to_date"] = st.n_withdrawn_to_date.fillna(0.0)
    elif "n_withdrawn_to_date" in e.columns and len(st):
        # batch input: withdrawn courses are not in the upload, so the count must be supplied per student-term
        wd = pd.to_numeric(e["n_withdrawn_to_date"], errors="coerce").groupby([e.student_id, e.term_id]).max().rename("n_withdrawn_to_date")
        st = st.merge(wd.reset_index(), on=["student_id", "term_id"], how="left")
    else:
        st["n_withdrawn_to_date"] = 0.0
    tr = bundle.table("term_records") if bundle is not None else pd.DataFrame()
    if len(tr):
        st = st.merge(tr[["student_id", "term_id", "term_gpa"]].rename(columns={"term_gpa": "y_term_gpa"}),
                      on=["student_id", "term_id"], how="left")
    else:
        st["y_term_gpa"] = np.nan
    feats = ["n_courses", "credits_load", "prior_cgpa", "prior_credits", "prior_fail_rate", "admission_score",
             "cw_score_on_due_min", "cw_n_missing_sum", "n_withdrawn_to_date"] + [c_ for c_ in TERM_MEAN_COLS if c_ in st.columns]
    return st, feats


TERM_FEATURE_INFO = [
    FeatureInfo("n_courses", "Courses enrolled this term at the cut-off.", "context"),
    FeatureInfo("credits_load", "Credits enrolled this term at the cut-off.", "context"),
    FeatureInfo("n_withdrawn_to_date", "Courses already withdrawn this term by the cut-off.", "context", True),
    FeatureInfo("cw_score_on_due_min", "Lowest course coursework score (missing = 0) this term so far.", "coursework", True),
    FeatureInfo("cw_n_missing_sum", "Coursework items missing across the term's courses.", "coursework", True),
]
