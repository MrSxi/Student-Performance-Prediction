"""Week-index convention and checkpoint cut-offs.

Time is an integer *day offset* from each course offering's first teaching day (day 0).
Teaching week w (w >= 1) covers days 7(w-1) .. 7w-1. A checkpoint at week k has an
inclusive cut-off day of 7k-1, i.e. "end of week k". Week 0 is "before classes" and its
cut-off is day -1. A record is visible at a checkpoint only if its day <= cut-off.

Day offsets avoid time-zone ambiguity: adapters convert local timestamps to local dates
first (institution time zone) and then to offsets.
"""

from __future__ import annotations

import math


def cutoff_day(checkpoint_week: int) -> int:
    if checkpoint_week < 0:
        raise ValueError("checkpoint week must be >= 0")
    return 7 * checkpoint_week - 1


def effective_cutoff(checkpoint_cutoff: float, exam_start_day: float | None) -> float:
    """Feature cut-off for one offering: the checkpoint cut-off, but never inside the final-exam period.
    "Week 16" therefore means "all coursework, before the final exam" even when the exam falls in week 16."""
    if exam_start_day is None or (isinstance(exam_start_day, float) and math.isnan(exam_start_day)):
        return float(checkpoint_cutoff)
    return float(min(checkpoint_cutoff, exam_start_day - 1))


def week_of_day(day: float) -> int:
    """Teaching week containing a day offset (days < 0 are week 0, i.e. pre-term)."""
    if day is None or (isinstance(day, float) and math.isnan(day)):
        raise ValueError("day is missing")
    return 0 if day < 0 else int(day // 7) + 1


def withdrawal_open_after(checkpoint_week: int, deadline_week: int | None) -> bool:
    """True if a withdrawal could still be recorded after this checkpoint's cut-off."""
    if deadline_week is None:
        return True
    return checkpoint_week < deadline_week


def withdrawal_deadline_day(deadline_week: int | None) -> float:
    return math.inf if deadline_week is None else float(cutoff_day(deadline_week))
