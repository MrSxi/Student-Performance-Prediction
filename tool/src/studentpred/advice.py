"""Plain-language reading of one stored prediction, for advisors and for the student report.

It turns the model's output into three things:
* the level of concern and what it means in words;
* what is helping and what may be making things harder, one sentence per reason group the model reported;
* suggested actions for an advisor.

These are fixed rules, not a model. Every suggestion is tied to a reason group the model reported and, where it
helps, to the student's own record at the cut-off (for example, how many coursework items are missing). Only
inputs that existed at the cut-off are read: outcome columns (y_*) are never touched. The suggestions are prompts
for a supportive conversation, not interventions shown to change outcomes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from .reviews import action_key
from .service import TIER_ELEVATED, TIER_HIGH, TIER_LOWER

MAX_ACTIONS = 5

# plain names for the model's reason groups (service.GROUP_LABELS holds the advisor-facing labels)
AREA = {"coursework": "Coursework", "attendance": "Attendance", "lms": "Online learning activity", "prior": "Earlier study record",
        "course": "This course", "context": "Study load and timing", "other": "Other factors"}
CONTROLLABLE = {"coursework", "attendance", "lms"}
LEVEL = {TIER_HIGH: ("High", "A priority for a check-in this week."),
         TIER_ELEVATED: ("Elevated", "Worth a check-in soon."),
         TIER_LOWER: ("Lower", "No urgent action needed.")}
MAX_LOWER_FOLLOW_UPS = 2  # at a Lower level, only light-touch points the student can act on


def _num(row: Mapping[str, Any] | None, key: str) -> float | None:
    if not row or key.startswith("y_"):
        return None
    try:
        v = float(row.get(key))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _n(x: float) -> str:
    return f"{x:.0f}"


def _items(n: float) -> str:
    return f"{_n(n)} item" + ("" if round(n) == 1 else "s")


def plain_event(dataset_id: str, has_withdrawals: bool) -> tuple[str, str]:
    """The risk event in everyday words: (after 'will', after 'later'), e.g. ('fail the course', 'failed the course')."""
    if dataset_id == "kuleuven":
        return "not pass the course at the first exam attempt", "did not pass the course at the first exam attempt"
    if has_withdrawals:
        return "fail or withdraw from the course", "failed or withdrew from the course"
    return "fail the course", "failed the course"


def in_100(p: float) -> int:
    return int(round(100 * p))


def per_100(p: float) -> str:
    """'about 38 in 100', without the odd 'about 0 in 100' at the extremes."""
    n = in_100(p)
    return "fewer than 1 in 100" if n < 1 else "more than 99 in 100" if n > 99 else f"about {n} in 100"


# ---------------------------------------------------------------- facts from the record at the cut-off
def _facts(group: str, row: Mapping[str, Any] | None, k: int, concern: bool) -> list[str]:
    """Short factual phrases for one reason group. For a concern only worrying facts are listed, for a strength only
    reassuring ones, so a sentence never says 'needs attention' next to a good number."""
    f: list[str] = []
    if group == "coursework":
        due, miss = _num(row, "cw_n_due"), _num(row, "cw_n_missing")
        score, pct = _num(row, "cw_score_mean"), _num(row, "cw_score_on_due_pct")
        late_days, frac_late = _num(row, "cw_lateness_mean"), _num(row, "cw_frac_late")
        if due is not None and due >= 1 and miss is not None:
            if concern and miss >= due:
                none = {1: "the one item due so far not handed in", 2: "neither of the two items due so far handed in"}
                f.append(none.get(int(round(due)), f"none of the {_items(due)} due so far handed in"))
            elif concern and miss >= 1:
                f.append(f"{_items(miss)} due so far not handed in")
            elif not concern and miss == 0:
                every = {1: "the one item", 2: "both items"}.get(int(round(due)), f"all {_items(due)}")
                f.append(f"{every} due so far handed in")
        if score is not None:
            if concern and (score < 55 or (pct is not None and pct < 0.3)):
                f.append(f"average mark so far {_n(score)} out of 100")
            elif not concern and score >= 60:
                f.append(f"average mark so far {_n(score)} out of 100")
        if concern and ((late_days is not None and late_days >= 2) or (frac_late is not None and frac_late >= 0.34)):
            f.append("work often handed in late")
    elif group == "lms":
        frac, recent_pct, idle = _num(row, "lms_active_week_frac"), _num(row, "lms_last2w_pct"), _num(row, "lms_days_since_active")
        total = _num(row, "lms_total")
        if concern and k >= 1 and ((frac is not None and frac == 0) or (total is not None and total == 0)):
            return ["no online activity at all so far"]
        if frac is not None and k >= 2:
            active = min(k, max(0, round(frac * k)))
            if (concern and frac < 0.75) or (not concern and frac >= 0.75):
                f.append(f"active online in {active} of {k} weeks")
        if recent_pct is not None:
            if concern and recent_pct < 0.3:
                f.append("less active than most classmates in the last two weeks")
            elif not concern and recent_pct > 0.6:
                f.append("more active than most classmates in the last two weeks")
        if concern and idle is not None and idle >= 7:
            f.append(f"no online activity in the last {_n(idle)} days")
    elif group == "attendance":
        att, recent = _num(row, "att_rate"), _num(row, "att_rate_last2w")
        if att is not None and ((concern and att < 0.8) or (not concern and att >= 0.8)):
            f.append(f"attended {in_100(att)}% of sessions so far")
        if concern and recent is not None and att is not None and recent < att - 0.1:
            f.append(f"attendance fell to {in_100(recent)}% in the last two weeks")
    elif group == "prior":
        attempts, cgpa = _num(row, "prior_attempts"), _num(row, "prior_cgpa")
        if concern and attempts is not None and attempts >= 1:
            f.append("this is a repeat attempt at the course")
        if cgpa is not None and ((concern and cgpa < 2.5) or (not concern and cgpa >= 3.0)):
            f.append(f"grade point average so far {cgpa:.2f}")
    elif group == "course":
        hist = _num(row, "course_hist_event_rate")
        if hist is not None and ((concern and hist >= 0.3) or (not concern and hist < 0.2)):
            f.append(f"in earlier runs, about {in_100(hist)} in 100 students did not complete it successfully")
    elif group == "context":
        credits, load, reg = _num(row, "studied_credits"), _num(row, "term_load"), _num(row, "registration_day")
        if concern and credits is not None and credits >= 120:
            f.append(f"a heavy study load this term ({_n(credits)} credits)")
        if concern and load is not None and load >= 3:
            f.append(f"{_n(load)} courses at the same time")
        if concern and reg is not None and reg > 0:
            f.append(f"registered {_n(reg)} days after the course started")
    return f


def _sentence(group: str, concern: bool, facts: list[str]) -> str:
    head = {
        ("coursework", True): "Coursework needs attention", ("coursework", False): "Coursework is on track",
        ("lms", True): "Online learning activity is lower than expected", ("lms", False): "Regular online learning activity",
        ("attendance", True): "Attendance is lower than expected", ("attendance", False): "Good attendance",
        ("prior", True): "The earlier study record suggests extra support could help", ("prior", False): "A solid earlier study record",
        ("course", True): "This course has been demanding for many students", ("course", False): "Students usually do well in this course",
        ("context", True): "Study load or timing may be adding pressure", ("context", False): "Study load and timing look manageable",
    }.get((group, concern), "Other factors are raising the concern" if concern else "Other factors are helping")
    return f"{head}: {', '.join(facts)}." if facts else f"{head}."


def reasons(top_factors: list[dict] | None, row: Mapping[str, Any] | None, k: int) -> tuple[list[dict], list[dict]]:
    """(helping, concerns): one plain sentence per reason group, strongest first. No feature names."""
    helping: list[dict] = []
    concerns: list[dict] = []
    for fct in top_factors or []:
        g = fct.get("group", "other")
        concern = float(fct.get("contribution", 0)) > 0
        item = {"group": g, "area": AREA.get(g, AREA["other"]), "can_change": g in CONTROLLABLE,
                "text": _sentence(g, concern, _facts(g, row, k, concern))}
        (concerns if concern else helping).append(item)
    return helping, concerns


# ---------------------------------------------------------------- suggested actions
def _action(kind: str, title: str, detail: str, because: str, group: str | None = None) -> dict:
    # key: a stable id, so an advisor's accept/reject decision (reviews.py) stays attached to this action
    return {"key": action_key(title), "kind": kind, "title": title, "detail": detail, "because": because, "group": group}


def _group_action(g: str, row: Mapping[str, Any] | None, k: int) -> dict | None:
    because = f"{AREA.get(g, AREA['other'])} is raising the level of concern."
    if g == "coursework":
        due, miss = _num(row, "cw_n_due"), _num(row, "cw_n_missing")
        score, pct = _num(row, "cw_score_mean"), _num(row, "cw_score_on_due_pct")
        late, frac_late = _num(row, "cw_lateness_mean"), _num(row, "cw_frac_late")
        if miss is not None and miss >= 1:
            verb = "has" if round(miss) == 1 else "have"
            return _action("support", "Follow up on missing coursework",
                           f"{_items(miss)} due by now {verb} not been handed in. Ask what got in the way and agree a realistic plan "
                           "to catch up, including any extension options.", because, g)
        if (late is not None and late >= 2) or (frac_late is not None and frac_late >= 0.34):
            return _action("support", "Help with planning around deadlines",
                           "Work has often been handed in late. A simple weekly plan, or reminders a few days before each deadline, may help.",
                           because, g)
        if (score is not None and score < 55) or (pct is not None and pct < 0.3):
            return _action("support", "Offer help with the course content",
                           "Marks so far are below most classmates'. Suggest tutor support, a study group, or going through the feedback on "
                           "marked work together.", because, g)
        if due is not None and due < 1:
            return None  # nothing due yet: nothing specific to follow up
        return _action("support", "Review coursework progress together",
                       "Look at recent coursework and feedback with the student and agree one or two next steps.", because, g)
    if g == "lms":
        idle = _num(row, "lms_days_since_active")
        if idle is not None and idle >= 7:
            return _action("support", "Help the student re-engage with the online course",
                           f"There has been no online activity for {_n(idle)} days. Ask about access, time or motivation, and point to this "
                           "week's key materials.", because, g)
        return _action("support", "Encourage a regular study routine",
                       "Online activity is lower than expected. Suggest fixed weekly study times, starting with the materials for the next "
                       "assessment.", because, g)
    if g == "attendance":
        return _action("support", "Talk about attendance",
                       "Attendance has been lower than expected. Ask about anything getting in the way (timetable, travel, health, work) and "
                       "what would help.", because, g)
    if g == "prior":
        attempts = _num(row, "prior_attempts")
        if attempts is not None and attempts >= 1:
            return _action("support", "Build on the earlier attempt",
                           "The student has taken this course before. Ask what made it hard last time and connect them early with support "
                           "for those parts.", because, g)
        return _action("support", "Offer study-skills support early",
                       "Point to study-skills resources, tutoring or peer mentoring before the next assessment.", because, g)
    if g == "course":
        return _action("support", "Share course-specific help",
                       "Many students find this course demanding. Make sure the student knows about tutor office hours, study groups and "
                       "revision sessions.", because, g)
    if g == "context":
        credits, load, reg = _num(row, "studied_credits"), _num(row, "term_load"), _num(row, "registration_day")
        if (credits is not None and credits >= 120) or (load is not None and load >= 3):
            return _action("support", "Check the overall workload",
                           "The study load this term is heavy. Talk about time planning and whether the load fits around other commitments.",
                           because, g)
        if reg is not None and reg > 0:
            return _action("support", "Check catching up after a late start",
                           "The student registered after the course started. Check that the early material has been covered.", because, g)
        return _action("support", "Check how the course fits around other commitments",
                       "Talk about time planning for the rest of the term.", because, g)
    return None


def actions(risk: Mapping[str, Any], helping: list[dict], concerns: list[dict], top_factors: list[dict] | None,
            row: Mapping[str, Any] | None, k: int, next_checkpoint: int | None, withdrawal_open: bool) -> list[dict]:
    """Suggested actions, most urgent first, at most MAX_ACTIONS."""
    status = risk.get("status")
    nxt = f"week {next_checkpoint}" if next_checkpoint is not None else "the next check-in"
    out: list[dict] = []
    if status == "insufficient_history":
        out.append(_action("routine", "Welcome the student and point to support early",
                           "There is no individual information yet. Make sure the student knows where to find study support, and look again at "
                           f"{nxt}.", "No individual record is available before classes start."))
        return out
    if status == "no_signal":
        out.append(_action("routine", "Rely on direct contact for now",
                           f"No reliable individual estimate is available at this check-in. Use your own contact with the student and look again "
                           f"at {nxt}.", "The tool could not tell students apart reliably at this point in the course."))
        return out
    if status != "ok":
        return out
    tier = risk.get("tier") or ""
    if tier == TIER_HIGH:
        out.append(_action("priority", "Reach out this week",
                           "This student is among those with the highest level of concern in the group. A short, friendly check-in can find "
                           "out what support would help.", "The level of concern is High."))
    elif tier == TIER_ELEVATED:
        out.append(_action("support", "Plan a check-in",
                           "Get in touch in the next week or two to ask how the course is going and whether anything is getting in the way.",
                           "The level of concern is Elevated."))
    lower = tier not in (TIER_HIGH, TIER_ELEVATED)
    raising = sorted([x for x in (top_factors or []) if float(x.get("contribution", 0)) > 0],
                     key=lambda x: (x.get("group") not in CONTROLLABLE, -float(x.get("contribution", 0))))
    if lower:  # light touch: only points the student can act on, and only a couple of them
        raising = [x for x in raising if x.get("group") in CONTROLLABLE]
    follow: list[dict] = []
    for fct in raising:
        a = _group_action(fct.get("group", "other"), row, k)
        if a and all(a["title"] != b["title"] for b in follow):
            follow.append(a)
        if len(follow) >= (MAX_LOWER_FOLLOW_UPS if lower else MAX_ACTIONS - 2):
            break
    if lower:
        out.append(_action("routine", "No urgent action needed",
                           f"Keep the usual contact and look again at {nxt}."
                           + (" If you are in touch anyway, the points below are worth a mention." if follow else ""),
                           "The level of concern is Lower."))
    out.extend(follow)
    strengths = [h["area"].lower() for h in helping if h["can_change"]]
    if strengths and len(out) < MAX_ACTIONS:
        what = " and ".join(strengths[:2])
        out.append(_action("strength", "Recognise what is going well",
                           f"Mention the student's {what}. Specific, positive feedback helps keep good habits going.",
                           f"{what[0].upper() + what[1:]} {'are' if len(strengths[:2]) > 1 else 'is'} lowering the level of concern."))
    if tier in (TIER_HIGH, TIER_ELEVATED) and withdrawal_open and len(out) < MAX_ACTIONS:
        out.append(_action("support", "Make sure options are discussed before any decision to withdraw",
                           "If the student is thinking about withdrawing, check they get advice on their options and deadlines first.",
                           "Withdrawal is still possible after this check-in."))
    return out[:MAX_ACTIONS]


# ---------------------------------------------------------------- one prediction, read in plain words
def read_prediction(pred: Mapping[str, Any] | None, row: Mapping[str, Any] | None, k: int, *, dataset_id: str, has_withdrawals: bool,
                    next_checkpoint: int | None, withdrawal_open: bool) -> dict:
    """Everything the 'Actions to help student' box and the PDF report need for one course at one checkpoint."""
    outputs = (pred or {}).get("outputs", {})
    risk = outputs.get("risk_fw", {}) or {}
    event, event_past = plain_event(dataset_id, has_withdrawals)
    helping, concerns = reasons(risk.get("top_factors"), row, k) if risk.get("status") == "ok" else ([], [])
    level: dict[str, Any] = {"status": risk.get("status")}
    if risk.get("status") == "ok":
        name, meaning = LEVEL.get(risk.get("tier") or TIER_LOWER, LEVEL[TIER_LOWER])
        p = float(risk["probability"])
        level.update({"name": name, "meaning": meaning, "per_100": in_100(p), "calibrated": bool(risk.get("calibrated")),
                      "sentence": (f"Of past students with a similar record at this point, {per_100(p)} later {event_past}."
                                   if risk.get("calibrated") else
                                   f"Risk score {in_100(p)} out of 100, where higher means more concern.")})
    elif risk.get("status") in ("insufficient_history", "no_signal"):
        b = risk.get("course_baseline_probability")
        level.update({"name": "Not available", "meaning": "No individual estimate at this check-in.",
                      "sentence": ("No individual estimate yet." + (f" In earlier runs of this course, {per_100(b)} students later "
                                                                     f"{event_past}." if b is not None else ""))})
    else:
        level.update({"name": "Not available", "meaning": "", "sentence": risk.get("reason") or "No estimate available."})
    return {"event": event, "event_past": event_past, "level": level, "helping": helping, "concerns": concerns,
            "actions": actions(risk, helping, concerns, risk.get("top_factors"), row, k, next_checkpoint, withdrawal_open)}
