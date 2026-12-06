"""Leakage-safe splits. There is deliberately NO random row-level split in this module.

* term_forward: train on earlier terms, fit calibration/conformal/thresholds and select models on the
  next term, and test once on the latest term(s).
* grouped_folds: GroupKFold by student inside the training terms (hyper-parameter tuning only), so
  one student's rows never sit on both sides of a fold.
* course_holdout_groups: deterministic partition of courses for a course-transfer check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold


@dataclass
class TermSplit:
    train: list[str]
    calibration: list[str]
    test: list[str]
    unit = "term"
    column = "term_id"

    def describe(self) -> str:
        return (f"train terms {', '.join(self.train)}; calibration/selection term(s) {', '.join(self.calibration)}; "
                f"held-out test term(s) {', '.join(self.test)}")


@dataclass
class CourseSplit:
    """Whole courses held out within one term (single-semester datasets such as SED): no course appears in two parts.
    Students may take courses in several parts at once; their outcomes in other courses are never features."""
    train: list[str]
    calibration: list[str]
    test: list[str]
    unit = "course"
    column = "course_id"

    def describe(self) -> str:
        return (f"whole courses held out within one term: {len(self.train)} training courses; {len(self.calibration)} "
                f"calibration/selection courses; {len(self.test)} held-out test courses")


def split_for(terms: pd.DataFrame, term_split: dict[str, list[str]] | None = None,
              course_split: dict[str, list[str]] | None = None) -> TermSplit | CourseSplit:
    if course_split is not None:
        parts = [set(course_split[k]) for k in ("train", "calibration", "test")]
        if parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]:
            raise ValueError("train, calibration and test courses must be disjoint")
        if not all(parts):
            raise ValueError("each part of a course split needs at least one course")
        return CourseSplit(course_split["train"], course_split["calibration"], course_split["test"])
    return term_forward(terms, term_split)


def term_forward(terms: pd.DataFrame, explicit: dict[str, list[str]] | None = None) -> TermSplit:
    order = terms.sort_values("term_order").term_id.tolist()
    if explicit:
        sp = TermSplit(explicit["train"], explicit["calibration"], explicit["test"])
    else:
        if len(order) < 3:
            raise ValueError("term-forward evaluation needs at least 3 terms (train, calibration, test)")
        sp = TermSplit(order[:-2], [order[-2]], [order[-1]])
    pos = {t: i for i, t in enumerate(order)}
    for part in (sp.train, sp.calibration, sp.test):
        missing = [t for t in part if t not in pos]
        if missing:
            raise ValueError(f"split refers to unknown terms {missing}")
    if set(sp.train) & set(sp.calibration) or set(sp.train) & set(sp.test) or set(sp.calibration) & set(sp.test):
        raise ValueError("train, calibration and test terms must be disjoint")
    if max(pos[t] for t in sp.train) >= min(pos[t] for t in sp.calibration) or \
            max(pos[t] for t in sp.calibration) >= min(pos[t] for t in sp.test):
        raise ValueError("splits must move forward in time: train < calibration < test")
    return sp


def assign(df: pd.DataFrame, split: TermSplit | CourseSplit, term_col: str | None = None) -> pd.Series:
    col = term_col or split.column
    out = pd.Series("unused", index=df.index)
    if col not in df.columns:  # e.g. student-term rows under a course split: the split does not apply
        return out
    out[df[col].isin(split.train)] = "train"
    out[df[col].isin(split.calibration)] = "calibration"
    out[df[col].isin(split.test)] = "test"
    return out


def grouped_folds(groups: pd.Series, n_splits: int = 3) -> list[tuple[np.ndarray, np.ndarray]]:
    g = groups.astype(str).values
    n = min(n_splits, len(np.unique(g)))
    if n < 2:
        return []
    return list(GroupKFold(n_splits=n).split(np.zeros(len(g)), groups=g))


def course_holdout_groups(courses: list[str], n_groups: int = 2) -> dict[str, int]:
    """Deterministic course -> group assignment (sorted round-robin) for a course-transfer check."""
    return {c: i % n_groups for i, c in enumerate(sorted(set(courses)))}
