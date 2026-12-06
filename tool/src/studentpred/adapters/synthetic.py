"""SYNTHETIC sample institution ("SYNTH-U").

Generated from a simple latent-ability simulation so that every output (term GPA, letter grade,
both risk events) can be exercised end to end. It is NOT real data, it is NOT AURAK data, and any
metric computed on it says nothing about real-world performance. Every bundle built here is
flagged is_synthetic=True and the UI shows a SYNTHETIC banner.

Calendar follows the configurable settings: 15 teaching weeks, final exam in week 16, and
withdrawals only up to the configured withdrawal deadline (default end of week 8).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import Settings
from ..schema import DatasetBundle, OutcomeScale, TargetSupport
from ..timeline import cutoff_day

ASSESSMENT_PLAN = [  # (kind, due week, weight as % of the course mark, is_final_exam)
    ("quiz", 3, 5.0, False), ("assignment", 5, 10.0, False), ("midterm", 8, 20.0, False),
    ("quiz", 10, 5.0, False), ("assignment", 12, 10.0, False), ("project", 14, 20.0, False),
    ("final_exam", 16, 30.0, True),
]
LMS_SUBTYPES = ["content", "quiz", "forum"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def build(settings: Settings, n_students: int = 1200, n_terms: int = 8, n_courses: int = 16, seed: int = 7) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    scale = settings.grading_scale
    teaching_weeks = settings.calendar.teaching_weeks
    deadline_week = settings.calendar.withdrawal_deadline_week

    terms = pd.DataFrame({"term_id": [f"SYN-T{i + 1}" for i in range(n_terms)], "term_order": np.arange(n_terms),
                          "label": [f"Synthetic term {i + 1}" for i in range(n_terms)]})
    courses = [f"SYN{100 + i}" for i in range(n_courses)]
    course_diff = dict(zip(courses, rng.normal(0, 0.45, n_courses), strict=True))
    course_credits = dict(zip(courses, rng.choice([3.0, 3.0, 3.0, 4.0], n_courses), strict=True))

    sid = np.array([f"S{100000 + i}" for i in range(n_students)])
    ability = rng.normal(0, 1, n_students)
    entry = rng.integers(0, n_terms, n_students)  # new students enter in every term, including the test term
    stay = rng.integers(3, 7, n_students)
    has_adm = rng.random(n_students) > 0.06  # ~6% transfer students without an admission score
    adm = np.clip(72 + 9 * ability + rng.normal(0, 6, n_students), 40, 100)
    students = pd.DataFrame({"student_id": sid, "admission_score": np.where(has_adm, adm.round(1), np.nan),
                             "entry_term_id": [terms.term_id[e] for e in entry]})
    audit = pd.DataFrame({"student_id": sid,
                          "gender": rng.choice(["Female", "Male"], n_students),
                          "nationality_group": rng.choice(["Group A", "Group B", "Group C"], n_students, p=[0.4, 0.35, 0.25])})

    exam_start = 7.0 * (settings.calendar.final_exam_week - 1)  # first day of the final-exam week
    offerings = [{"offering_id": f"{c}_{t}", "course_id": c, "term_id": t, "credits": course_credits[c],
                  "length_days": 7.0 * (teaching_weeks + 1), "start_date": "", "exam_start_day": exam_start}
                 for t in terms.term_id for c in courses]
    offerings_df = pd.DataFrame(offerings)

    # enrollments
    rows = []
    for i in range(n_students):
        for t in range(entry[i], min(n_terms, entry[i] + stay[i])):
            k = min(int(rng.integers(3, 6)), n_courses)
            for c in rng.choice(courses, size=k, replace=False):
                rows.append((i, t, c))
    en = pd.DataFrame(rows, columns=["s", "t", "course"])
    n = len(en)
    term_shock = rng.normal(0, 0.55, (n_students, n_terms))
    a = ability[en.s.values]
    m = term_shock[en.s.values, en.t.values]
    d = en.course.map(course_diff).values
    en["enrollment_id"] = [f"E{1000000 + j}" for j in range(n)]
    en["student_id"] = sid[en.s.values]
    en["offering_id"] = en.course + "_" + terms.term_id.values[en.t.values]
    late_reg = rng.random(n) < 0.05
    en["registration_day"] = np.where(late_reg, rng.integers(0, 6, n), -rng.integers(1, 40, n)).astype(float)

    # assessments
    arows = []
    for off in offerings_df.offering_id:
        for j, (kind, wk, w, fin) in enumerate(ASSESSMENT_PLAN):
            due = cutoff_day(wk) - 2 if not fin else cutoff_day(wk) - 3
            arows.append({"assessment_id": f"{off}_A{j + 1}", "offering_id": off, "kind": kind, "due_day": float(due),
                          "weight": w, "is_final_exam": fin})
    assessments = pd.DataFrame(arows)

    # scores (n x items)
    k_items = len(ASSESSMENT_PLAN)
    base = 84 + 7 * a[:, None] + 5 * m[:, None] - 5 * d[:, None]
    drift = np.linspace(0, 1, k_items)[None, :] * (4 * m[:, None])  # engagement shock grows over the term
    scores = np.clip(base + drift + rng.normal(0, 7, (n, k_items)), 0, 100)
    p_miss = _sigmoid(-3.6 - 1.6 * m - 0.9 * a)[:, None] * (1 + np.linspace(0, 1.5, k_items)[None, :])
    missing = rng.random((n, k_items)) < p_miss
    weights = np.array([w for _, _, w, _ in ASSESSMENT_PLAN])
    final_mark = (np.where(missing, 0, scores) * weights).sum(1) / weights.sum()

    # withdrawals: only in weeks 5..deadline, driven by the running mark on items due BEFORE the withdrawal week
    # (a student cannot react to a mark that does not exist yet)
    if deadline_week is None:
        deadline_week = teaching_weeks
    w_week = rng.integers(5, deadline_week + 1, n) if deadline_week >= 5 else np.full(n, deadline_week)
    item_week = np.array([wk for _, wk, _, _ in ASSESSMENT_PLAN])
    is_cw = np.array([not fin for _, _, _, fin in ASSESSMENT_PLAN])
    known_w = weights[None, :] * ((item_week[None, :] < w_week[:, None]) & is_cw[None, :])
    running = (np.where(missing, 0, scores) * known_w).sum(1) / np.maximum(known_w.sum(1), 1e-9)
    p_w = _sigmoid(-3.6 + 0.12 * (65 - running) - 0.8 * m)
    withdraw = (rng.random(n) < p_w) & (deadline_week >= 5)
    en["withdrawal_day"] = np.where(withdraw, (w_week - 1) * 7 + rng.integers(0, 7, n), np.nan).astype(float)

    letters = np.array([scale.letter_for_pct(x) for x in final_mark])
    en["outcome_label"] = np.where(withdraw, "W", letters)
    en["final_mark"] = np.where(withdraw, np.nan, final_mark.round(2))

    # assessment results (no rows for missing items; nothing after withdrawal)
    res = []
    late = np.clip(rng.normal(0, 1.2, (n, k_items)), -3, 4).round()
    for j, (_, wk, _, fin) in enumerate(ASSESSMENT_PLAN):
        due = (cutoff_day(wk) - 2) if not fin else cutoff_day(wk) - 3
        sub_day = due + late[:, j]
        keep = ~missing[:, j] & ~(withdraw & (sub_day >= en["withdrawal_day"].fillna(1e9).values))
        res.append(pd.DataFrame({"enrollment_id": en.enrollment_id.values[keep],
                                 "assessment_id": (en.offering_id.values[keep] + f"_A{j + 1}"),
                                 "submitted_day": sub_day[keep], "score": scores[keep, j].round(1)}))
    results = pd.concat(res, ignore_index=True)

    # weekly activity (aggregated per teaching week; day = last day of that week, never straddles a cut-off)
    weeks = np.arange(1, teaching_weeks + 1)
    wdecay = np.where(m[:, None] < 0, 0.06 * weeks[None, :] * -m[:, None], 0)
    p_att = _sigmoid(1.6 + 0.7 * a[:, None] + 1.1 * m[:, None] - wdecay)
    present = rng.binomial(2, p_att)
    lam = np.exp(2.0 + 0.35 * a[:, None] + 0.55 * m[:, None] - 0.5 * wdecay)
    w_end = en["withdrawal_day"].fillna(1e9).values[:, None]
    week_last_day = (weeks * 7 - 1)[None, :]
    active = week_last_day <= np.maximum(w_end, -1) + 6  # stop logging the week after withdrawal
    act_frames = []
    ids = np.repeat(en.enrollment_id.values, teaching_weeks)
    days = np.tile(week_last_day[0], n).astype(float)
    mask = active.ravel()
    act_frames.append(pd.DataFrame({"enrollment_id": ids[mask], "day": days[mask], "channel": "attendance",
                                    "subtype": "present", "value": present.ravel()[mask].astype(float)}))
    act_frames.append(pd.DataFrame({"enrollment_id": ids[mask], "day": days[mask], "channel": "attendance",
                                    "subtype": "scheduled", "value": 2.0}))
    for st, mult in zip(LMS_SUBTYPES, [1.0, 0.35, 0.25], strict=True):
        clicks = rng.poisson(lam * mult).ravel()
        keep = mask & (clicks > 0)
        act_frames.append(pd.DataFrame({"enrollment_id": ids[keep], "day": days[keep], "channel": "lms",
                                        "subtype": st, "value": clicks[keep].astype(float)}))
    activity = pd.concat(act_frames, ignore_index=True)

    # term records (true term GPA on the configured scale; withdrawn courses carry no grade points)
    graded = en[en.outcome_label != "W"].copy()
    graded["credits"] = graded.course.map(course_credits)
    graded["points"] = graded.outcome_label.map(scale.points_for)
    graded["term_id"] = terms.term_id.values[graded.t.values]
    tr = graded.groupby(["student_id", "term_id"]).apply(
        lambda g: pd.Series({"term_gpa": float(np.average(g.points, weights=g.credits)), "credits": float(g.credits.sum())}),
        include_groups=False).reset_index()

    enrollments = en[["enrollment_id", "student_id", "offering_id", "registration_day", "withdrawal_day",
                      "outcome_label", "final_mark"]].copy()
    letters_low_high = scale.letters_low_to_high
    targets = {
        "term_gpa": TargetSupport(True, "true", f"Term GPA on the configured {scale.name} (SYNTHETIC values)."),
        "letter": TargetSupport(True, "true", "Final letter grade per course on the configured grading scale (SYNTHETIC)."),
        "risk_fw": TargetSupport(True, "true", "Final grade F, or a withdrawal recorded after the checkpoint (withdrawals only possible up to the configured deadline)."),
        "risk_gpa": TargetSupport(True, "true", "Term GPA below the configured threshold."),
        "score_proxy": TargetSupport(False, "unsupported", "", "Not needed: the true final mark and GPA exist in this dataset."),
    }
    return DatasetBundle(
        dataset_id="synthetic", dataset_version=f"synth-seed{seed}-n{n_students}", mode="sample", is_synthetic=True,
        provenance="Generated by studentpred.adapters.synthetic (latent-ability simulation). Not real students.",
        licence="Generated sample; no licence restrictions; contains no personal data.",
        tables={"students": students, "terms": terms, "offerings": offerings_df, "enrollments": enrollments,
                "assessments": assessments, "assessment_results": results, "activity": activity,
                "term_records": tr, "audit_attributes": audit},
        outcome_scale=OutcomeScale(labels=letters_low_high, failing_labels=list(scale.failing_letters), kind="true",
                                   name=scale.name, description="Configured letter-grade scale (lowest first).",
                                   points={b.letter: b.points for b in scale.bands}),
        targets=targets, activity_subtypes=LMS_SUBTYPES, has_attendance=True,
        withdrawal_deadline_week=settings.calendar.withdrawal_deadline_week,
        score_release_lag_days={"default": settings.calendar.score_release_lag_days},
        calendar_note=f"{teaching_weeks} teaching weeks; final exam in week {settings.calendar.final_exam_week} (features stop the day before it); "
                      f"withdrawals up to week {settings.calendar.withdrawal_deadline_week}; coursework scores visible "
                      f"{settings.calendar.score_release_lag_days:g} days after submission.",
        notes=["SYNTHETIC SAMPLE: results demonstrate the pipeline only and are not evidence of real performance.",
               "Synthetic letter grades and term GPAs are computed from the same simulated marks that feed the coursework features, "
               "so synthetic GPA and letter-grade metrics are partly circular: they show the heads run, not that they would work on real grades."],
    )
