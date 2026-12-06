"""Subgroup audit for the risk head. Protected attributes are joined here for AUDITING ONLY;
they are never model inputs. Groups below the configured minimum size or event count are
suppressed rather than reported, because their estimates would be unstable."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve


def abroca(y_a: np.ndarray, p_a: np.ndarray, y_b: np.ndarray, p_b: np.ndarray) -> float:
    """Absolute Between-ROC Area (Gardner, Brooks & Baker 2019): area between two ROC curves."""
    grid = np.linspace(0, 1, 501)
    fa, ta, _ = roc_curve(y_a, p_a)
    fb, tb, _ = roc_curve(y_b, p_b)
    return float(np.trapezoid(np.abs(np.interp(grid, fa, ta) - np.interp(grid, fb, tb)), grid))


def subgroup_report(df: pd.DataFrame, y_col: str, p_col: str, attributes: list[str], threshold: float,
                    min_size: int, min_events: int, high_col: str | None = None) -> dict:
    """`threshold` = the Elevated cut-off. `high_col` (optional, boolean) marks rows in the capacity-limited
    High tier, which is the list advisors would actually work through."""
    out: dict = {"threshold": threshold, "min_group_size": min_size, "min_group_events": min_events,
                 "high_tier_reported": high_col is not None, "attributes": {}}
    for attr in attributes:
        if attr not in df.columns:
            continue
        rows, suppressed = [], []
        for g, d in df.groupby(df[attr].astype(str)):
            y, p = d[y_col].values.astype(int), d[p_col].values
            ev = int(y.sum())
            if len(d) < min_size or ev < min_events or len(d) - ev < min_events:
                suppressed.append({"group": g, "reason": f"n={len(d)} or events={ev} below minimum"})
                continue
            flag = p >= threshold
            rest = df[df[attr].astype(str) != g]
            row = {"group": g, "n": int(len(d)), "events": ev, "event_rate": float(y.mean()),
                   "mean_predicted": float(p.mean()), "calibration_in_the_large": float(p.mean() - y.mean()),
                   "recall_at_threshold": float(flag[y == 1].mean()) if ev else float("nan"),
                   "false_positive_rate": float(flag[y == 0].mean()) if (y == 0).any() else float("nan"),
                   "flag_rate": float(flag.mean()), "pr_auc": float(average_precision_score(y, p))}
            if high_col is not None:
                hi = d[high_col].values.astype(bool)
                row["high_tier_rate"] = float(hi.mean())
                row["recall_high_tier"] = float(hi[y == 1].mean()) if ev else float("nan")
                row["precision_high_tier"] = float(y[hi].mean()) if hi.any() else float("nan")
            ry = rest[y_col].values.astype(int)
            if len(np.unique(ry)) > 1 and len(np.unique(y)) > 1:
                row["abroca_vs_rest"] = abroca(y, p, ry, rest[p_col].values)
            rows.append(row)
        out["attributes"][attr] = {"groups": rows, "suppressed": suppressed}
    return out
