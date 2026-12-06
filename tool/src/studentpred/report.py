"""Plain-language PDF report for one student: every course in the term, each at the check-in week chosen on the
One student page. Written for advisors and students alike, so it avoids technical terms: no model names, feature
names, calibration methods or explanation methods. The wording comes from advice.py, which the dashboard's
"Actions to help student" box also uses, so the report and the screen always agree.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from . import advice
from .pdfwriter import Canvas, text_width, wrap
from .reviews import apply_review, review_id

INK, INK2, INK3, LINE, SOFT = "#1d1d1f", "#5f5f66", "#8e8e93", "#e2e2e7", "#f5f5f7"
BLUE, BLUE_T, RED, RED_T, AMBER, AMBER_T, GREEN, GREEN_T = ("#0071e3", "#eaf2fd", "#d70015", "#fdecee", "#a05a00", "#fff3e0",
                                                            "#1f7a35", "#e7f4ea")
LEVEL_COLORS = {"High": (RED, RED_T), "Elevated": (AMBER, AMBER_T), "Lower": (GREEN, GREEN_T)}
KIND_COLORS = {"priority": RED, "support": BLUE, "strength": "#34c759", "routine": INK3, "manual": "#5e5ce6"}
DATASET_NAMES = {"oulad": "the Open University Learning Analytics Dataset (OULAD)", "kuleuven": "a KU Leuven course dataset",
                 "sed": "the Student Engagement Dataset (SED), Universiti Malaya", "synthetic": "generated sample data"}

PAGE_W, PAGE_H = 595.28, 841.89
M = 50.0                  # side margins
CW = PAGE_W - 2 * M       # content width
TOP, BOTTOM = 48.0, 74.0  # top margin and the space kept for the footer


def _date_text(d: date) -> str:
    return f"{d.day} {d.strftime('%B')} {d.year}"


def _in100(v: float) -> str:
    """A value on the 0-100 scale: one decimal below 10 (rare outcomes), whole numbers otherwise."""
    return f"{v:.1f}".rstrip("0").rstrip(".") if v < 10 else f"{v:.0f}"


class Flow:
    """A cursor that moves down the page and starts a new page when the next block would not fit."""

    def __init__(self, c: Canvas):
        self.c = c
        self.y = TOP
        c.new_page()

    def need(self, h: float) -> None:
        if self.y + h > PAGE_H - BOTTOM:
            self.c.new_page()
            self.y = TOP

    def room(self) -> float:
        return PAGE_H - BOTTOM - self.y

    def lines(self, text: str, size: float = 10, font: str = "regular", color: str = INK, x: float = M, width: float = CW,
              lead: float = 1.42, keep: bool = True) -> float:
        """Wrapped text from the cursor down. Returns the height used."""
        ls = wrap(text, size, font, width)
        lh = size * lead
        if keep:
            self.need(lh * len(ls))
        for ln in ls:
            self.need(lh)
            self.c.text(x, self.y + size, ln, size, font, color)
            self.y += lh
        return lh * len(ls)

    def heading(self, text: str, size: float = 11.5, gap_before: float = 14, gap_after: float = 6) -> None:
        self.need(gap_before + size * 1.4 + 40)  # never leave a heading alone at the bottom of a page
        self.y += gap_before
        self.c.text(M, self.y + size, text, size, "bold", INK)
        self.y += size * 1.4 + gap_after


def _block_height(text: str, size: float, font: str, width: float, lead: float = 1.42) -> float:
    return len(wrap(text, size, font, width)) * size * lead


# ------------------------------------------------------------------------------------------------ sections
def _header(f: Flow, detail: dict, svc: Any, prepared: date) -> None:
    c = f.c
    c.text(M, f.y + 9, "STUDENT PROGRESS REPORT", 8.5, "bold", BLUE)
    f.y += 16
    c.text(M, f.y + 22, f"Student {detail['student_id']}", 22, "bold", INK)
    f.y += 32
    n = len(detail["courses"])
    c.text(M, f.y + 10, f"Term {detail['term_id']}  ·  {n} course{'s' if n != 1 else ''}  ·  Prepared {_date_text(prepared)}",
           10, "regular", INK2)
    f.y += 22
    man = svc.manifest
    if man.get("is_synthetic"):
        notice = "Sample report built from generated data. It is not about a real student."
    elif man.get("mode") == "public":
        notice = (f"Demonstration report built from {DATASET_NAMES.get(svc.dataset_id, 'a public dataset')}. It shows how the tool "
                  "describes a student's situation. It is not a real advising record.")
    else:
        notice = ""
    if notice:
        h = _block_height(notice, 9.5, "regular", CW - 28) + 16
        c.rect(M, f.y, CW, h, fill=AMBER_T, radius=8)
        f.y += 8
        f.lines(notice, 9.5, "regular", "#5c3400", x=M + 14, width=CW - 28)
        f.y += 8 + 10
    intro = ("This report describes how the student is doing in each course at a chosen check-in week: the level of concern, "
             "what is helping, what may be making things harder, and suggested next steps. It uses only information that was "
             "available by the end of that week.")
    f.lines(intro, 10, "regular", INK2)


def _overview(f: Flow, rows: list[tuple[str, int, dict]]) -> None:
    """A short table when the student has more than one course."""
    f.heading("At a glance", gap_before=16)
    c = f.c
    cols = (M, M + 150, M + 260)
    f.need(18 + 20 * len(rows))
    for x, t in zip(cols, ("Course", "Check-in", "Level of concern"), strict=True):
        c.text(x, f.y + 9, t, 8.5, "bold", INK3)
    f.y += 15
    for course, week, adv in rows:
        c.line(M, f.y, M + CW, f.y, LINE, 0.6)
        name = adv["level"].get("name", "Not available")
        c.text(cols[0], f.y + 13.5, f"Course {course}", 10, "bold", INK)
        c.text(cols[1], f.y + 13.5, f"Week {week}", 10, "regular", INK)
        col = LEVEL_COLORS.get(name, (INK2, SOFT))[0]
        c.circle(cols[2] + 4, f.y + 10, 3.2, fill=col)
        c.text(cols[2] + 13, f.y + 13.5, name, 10, "bold", col)
        f.y += 20


def _tiles(f: Flow, tiles: list[dict]) -> None:
    gap = 10
    w = (CW - gap * (len(tiles) - 1)) / len(tiles)
    subs = [wrap(t["sub"], 9, "regular", w - 24) if t.get("sub") else [] for t in tiles]
    h = 62 + 12.6 * max((len(s) for s in subs), default=0) + (10 if any(t.get("meter") is not None for t in tiles) else 0)
    f.need(h)
    c = f.c
    for i, t in enumerate(tiles):
        x = M + i * (w + gap)
        c.rect(x, f.y, w, h, fill="#ffffff", stroke=LINE, width=0.8, radius=9)
        lab_size = 8.5
        while lab_size > 6.5 and text_width(t["label"], lab_size, "bold") > w - 24:
            lab_size -= 0.5
        c.text(x + 12, f.y + 18, t["label"], lab_size, "bold", INK3)
        size = 17 if text_width(t["value"], 17, "bold") <= w - 24 else 13
        c.text(x + 12, f.y + 42, t["value"], size, "bold", t.get("color", INK))
        y = f.y + 50
        if t.get("meter") is not None:
            mw = w - 24
            c.rect(x + 12, y + 2, mw, 5, fill=LINE, radius=2.5)
            c.rect(x + 12, y + 2, max(5.0, mw * min(1.0, t["meter"])), 5, fill=t.get("color", BLUE), radius=2.5)
            y += 12
        for j, ln in enumerate(subs[i]):
            c.text(x + 12, y + 11 + 12.6 * j, ln, 9, "regular", INK2)
    f.y += h


def _chart(f: Flow, points: list[tuple[int, float | None]], threshold: float, current: int) -> str:
    """Level of concern (out of 100) at each check-in up to the current one. Returns a one-sentence summary."""
    h = 140.0
    f.need(h + 30)
    c = f.c
    x0, y0 = M, f.y
    left, right, top, bottom = 46.0, 26.0, 22.0, 24.0  # room for value labels above 100 and week labels at both ends
    pw, ph = CW - left - right, h - top - bottom

    def X(i: int) -> float:
        return x0 + left + (pw / 2 if len(points) == 1 else pw * i / (len(points) - 1))

    def Y(v: float) -> float:
        return y0 + top + ph * (1 - v / 100.0)

    c.rect(x0, y0, CW, h, fill="#ffffff", stroke=LINE, width=0.8, radius=9)
    for g in (0, 25, 50, 75, 100):
        c.line(x0 + left, Y(g), x0 + left + pw, Y(g), "#ececf0", 0.6)
        c.text(x0 + left - 6, Y(g) + 3, str(g), 7.5, "regular", INK3, align="right")
    thr = 100 * threshold
    c.line(x0 + left, Y(thr), x0 + left + pw, Y(thr), AMBER, 0.8, dash=(3, 3))
    known = [(i, w, v) for i, (w, v) in enumerate(points) if v is not None]
    # threshold label between the first two check-ins (points sit at both ends), on the side of the line away from the curve
    if len(points) >= 2:
        lx, align = (X(0) + X(1)) / 2, "center"
        near = [v for i, _w, v in known if i in (0, 1)]
    else:
        lx, align, near = x0 + left + 6, "left", [v for _i, _w, v in known]
    above_curve = bool(near) and sum(near) / len(near) > thr
    c.text(lx, Y(thr) + (10 if above_curve or thr < 8 else -4), f"Elevated from {_in100(thr)} in 100", 7.5, "regular", AMBER, align=align)
    c.polyline([(X(i), Y(v)) for i, _, v in known], RED, 1.6)
    for i, (w, v) in enumerate(points):
        c.text(X(i), y0 + h - 8, f"Week {w}", 8, "bold" if w == current else "regular", INK if w == current else INK3, align="center")
        if v is None:
            c.circle(X(i), Y(0), 3, fill="#ffffff", stroke=INK3, width=0.8)
            continue
        big = w == current
        c.circle(X(i), Y(v), 4.4 if big else 3.2, fill=RED, stroke="#ffffff" if big else None, width=1.2)
        c.text(X(i), Y(v) - 8, f"{v:.0f}", 8, "bold" if big else "regular", INK, align="center")
    f.y += h + 8
    if len(known) >= 2:
        (_, wa, a), (_, _, b) = known[0], known[-1]
        if abs(b - a) < 5:
            return f"The level of concern has stayed about the same since week {wa} ({a:.0f} in 100 then, {b:.0f} in 100 now)."
        return f"The level of concern has gone {'down' if b < a else 'up'} since week {wa}: from {a:.0f} in 100 to {b:.0f} in 100."
    if known:
        return "This is the first check-in with an individual estimate."
    return "No individual estimate is available yet."


def _bullets(f: Flow, items: list[str], color: str, empty: str) -> None:
    if not items:
        f.lines(empty, 10, "italic", INK2)
        return
    for it in items:
        f.need(_block_height(it, 10, "regular", CW - 18) + 4)
        f.c.circle(M + 4, f.y + 7.2, 2.8, fill=color)
        f.lines(it, 10, "regular", INK, x=M + 16, width=CW - 16)
        f.y += 4


def _steps(f: Flow, acts: list[dict]) -> None:
    if not acts:
        f.lines("No suggestions for this check-in.", 10, "italic", INK2)
        return
    for n, a in enumerate(acts, start=1):
        x, w = M + 26, CW - 26
        h = (_block_height(a["title"], 10, "bold", w) + _block_height(a["detail"], 10, "regular", w)
             + (_block_height("Why: " + a["because"], 8.8, "italic", w) if a.get("because") else 0) + 8)
        f.need(h)
        col = KIND_COLORS.get(a.get("kind", ""), INK3)
        f.c.circle(M + 9, f.y + 7.5, 8.5, fill=col)
        f.c.text(M + 9, f.y + 10.8, str(n), 9, "bold", "#ffffff", align="center")
        f.lines(a["title"], 10, "bold", INK, x=x, width=w, keep=False)
        f.lines(a["detail"], 10, "regular", INK, x=x, width=w, keep=False)
        if a.get("because"):
            f.lines("Why: " + a["because"], 8.8, "italic", INK2, x=x, width=w, keep=False)
        f.y += 8


def _course(f: Flow, course: dict, idx: int, svc: Any, first: bool, reviews: dict | None = None) -> None:
    tr = course["trajectory"]
    t = tr[idx]
    k = t["checkpoint"]
    adv = t.get("advice") or {}
    out = (t.get("prediction") or {}).get("outputs", {})
    lt, sp = out.get("letter", {}) or {}, out.get("score_proxy", {}) or {}
    if not first and f.room() < 360:
        f.c.new_page()
        f.y = TOP
    f.need(60)
    f.y += 18 if first else 26
    c = f.c
    c.rect(M, f.y, CW, 34, fill=SOFT, radius=8)
    c.text(M + 14, f.y + 22, f"Course {course['course_id']}", 13, "bold", INK)
    c.text(M + CW - 14, f.y + 21.5, f"Check-in at week {k}", 10, "regular", INK2, align="right")
    f.y += 34 + 12

    level = adv.get("level", {})
    name = level.get("name", "Not available")
    col = LEVEL_COLORS.get(name, (INK2, SOFT))[0]
    tiles = [{"label": "LEVEL OF CONCERN", "value": name, "color": col, "sub": level.get("meaning", ""),
              "meter": (level["per_100"] / 100.0) if level.get("per_100") is not None else None}]
    if lt.get("status") == "ok":
        if lt.get("p_passing") is not None:
            sub = f"{advice.in_100(lt['p_passing'])}% chance of a passing result"
        elif lt.get("p_C_or_better") is not None:
            sub = f"{advice.in_100(lt['p_C_or_better'])}% chance of C or better"
        else:
            sub = ""
        tiles.append({"label": "MOST LIKELY RESULT", "value": str(lt.get("predicted_grade", "")), "sub": sub})
    elif lt.get("status") in ("insufficient_history", "no_signal"):
        tiles.append({"label": "MOST LIKELY RESULT", "value": "Not yet", "sub": "Not enough information for a grade estimate."})
    if sp.get("status") == "ok":
        lo, hi = sp["interval"]
        mark = "final mark" if sp.get("kind") == "external" else "coursework score"
        tiles.append({"label": "EXPECTED " + mark.split()[-1].upper(), "value": f"{sp['value']:.0f} / 100",
                      "sub": f"{mark.capitalize()}, likely between {lo:.0f} and {hi:.0f} out of 100"})
    elif sp.get("status") == "no_signal":
        tiles.append({"label": "EXPECTED MARK", "value": "Not yet", "sub": "No reliable estimate at this check-in."})
    _tiles(f, tiles)
    f.y += 10
    f.lines(level.get("sentence", ""), 10, "regular", INK)
    if lt.get("status") == "ok" and lt.get("conditional_note"):
        f.lines("The result and mark assume the student stays enrolled in the course.", 9, "italic", INK2)

    f.heading("How the level of concern has changed")
    pts: list[tuple[int, float | None]] = []
    for e in tr[: idx + 1]:
        rk = ((e.get("prediction") or {}).get("outputs", {}) or {}).get("risk_fw", {}) or {}
        pts.append((e["checkpoint"], 100 * rk["probability"] if rk.get("status") == "ok" else None))
    summary = _chart(f, pts, svc.elevated_cutoff(k), k)
    if any(v is None for _, v in pts):
        summary += " Open circles mark check-ins without an individual estimate (for example, before classes start)."
    f.lines(summary, 9.5, "regular", INK2)

    f.heading("What is helping")
    _bullets(f, [x["text"] for x in adv.get("helping", [])], GREEN, "Nothing specific stood out at this check-in.")
    f.heading("What may be making things harder")
    _bullets(f, [x["text"] for x in adv.get("concerns", [])], AMBER, "Nothing specific stood out at this check-in.")
    review = (reviews or {}).get(review_id(course["enrollment_id"], k))
    acts, meta = apply_review(adv.get("actions", []), review)
    if meta:
        # the advisor's decision counts: rejected suggestions are left out, added actions are included
        f.heading("Agreed next steps")
        when = meta["reviewed_at"][:10]
        f.lines(f"Reviewed by {meta['reviewed_by']} on {when}.", 9, "italic", INK2)
        f.y += 2
        _steps(f, [a for a in acts if a["status"] != "rejected"])
    else:
        f.heading("Suggested next steps")
        f.lines("Not yet reviewed by an advisor.", 9, "italic", INK2)
        f.y += 2
        _steps(f, acts)


def _how_to_read(f: Flow, event: tuple[str, str], cutoff: float, threshold: float, mult: float = 2.0) -> None:
    will, later = event
    times = "twice" if mult == 2 else f"{mult:g} times"
    rare = (f" Because this outcome is rare, Elevated starts at {times} the usual rate ({_in100(100 * cutoff)} in 100) instead of "
            f"{_in100(100 * threshold)} in 100." if cutoff < threshold else "")
    items = [
        "The level of concern compares the student with past students who had a similar record at the same point in the course. "
        f"It is not a prediction that the student will {will.removesuffix(' from the course')}.",
        f"A level such as \"about 30 in 100\" means that, out of every 100 past students with a similar record, about 30 later "
        f"{later}. Many students at an Elevated level still succeed, especially with support.",
        f"Levels: Lower means no urgent action is needed. Elevated (from {_in100(100 * cutoff)} in 100) means a check-in is worthwhile."
        f"{rare} High marks the students with the highest level of concern in the group, a priority for a check-in this week.",
        "The reasons describe patterns in past records, not causes, and any estimate can be wrong. Use the report together with what "
        "you know about the student.",
        "Only information available by the end of the check-in week was used.",
    ]
    width = CW - 44
    h = 40 + sum(_block_height(x, 9.5, "regular", width) + 5 for x in items)
    f.need(h + 20)
    f.y += 20
    c = f.c
    c.rect(M, f.y, CW, h, fill=BLUE_T, radius=10)
    c.text(M + 16, f.y + 24, "How to read this report", 11.5, "bold", "#0b3d75")
    f.y += 36
    for x in items:
        c.circle(M + 21, f.y + 6.8, 2.4, fill="#0b3d75")
        f.lines(x, 9.5, "regular", "#0b3d75", x=M + 30, width=width, keep=False)
        f.y += 5
    f.y += 4


def _footers(c: Canvas, detail: dict) -> None:
    n = len(c.pages)
    for i in range(n):
        c.use_page(i)
        y = PAGE_H - 50
        c.line(M, y, M + CW, y, LINE, 0.6)
        c.text(M, y + 14, f"Student {detail['student_id']}  ·  Term {detail['term_id']}", 8.5, "regular", INK3)
        c.text(M + CW, y + 14, f"Page {i + 1} of {n}", 8.5, "regular", INK3, align="right")
        c.text(M, y + 26, "Advisory use only: a starting point for a supportive conversation, not a grade, a diagnosis or a decision.",
               8.5, "regular", INK3)


def pick_index(course: dict, weeks: dict[str, int] | None) -> int:
    """The check-in shown for a course: the week chosen on screen if it exists for the course, else the latest."""
    tr = course["trajectory"]
    want = (weeks or {}).get(str(course.get("enrollment_id"))) if weeks else None
    if want is None and weeks:
        want = weeks.get(str(course.get("course_id")))
    for i, t in enumerate(tr):
        if want is not None and t["checkpoint"] == int(want):
            return i
    return len(tr) - 1


def student_report(detail: dict, svc: Any, weeks: dict[str, int] | None = None, prepared: date | None = None,
                   created: datetime | None = None, reviews: dict | None = None) -> bytes:
    prepared = prepared or date.today()
    c = Canvas(title=f"Student progress report: {detail['student_id']}, term {detail['term_id']}")
    f = Flow(c)
    _header(f, detail, svc, prepared)
    chosen = [(course, pick_index(course, weeks)) for course in detail["courses"]]
    if len(chosen) > 1:
        _overview(f, [(co["course_id"], co["trajectory"][i]["checkpoint"], co["trajectory"][i].get("advice") or {}) for co, i in chosen])
    event = advice.plain_event(svc.dataset_id, bool(svc.manifest.get("has_withdrawals", True)))
    for n, (course, i) in enumerate(chosen):
        _course(f, course, i, svc, first=n == 0, reviews=reviews)
    week = chosen[0][0]["trajectory"][chosen[0][1]]["checkpoint"] if chosen else max(svc.checkpoints)
    _how_to_read(f, event, svc.elevated_cutoff(week), svc.settings.risk.elevated_threshold, svc.settings.risk.elevated_relative_multiplier)
    _footers(c, detail)
    return c.to_bytes(created)
