"""Literature replica: population rules, day cut-offs, split designs and a small SYNTHETIC end-to-end run."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

from conftest import make_bundle
from studentpred.features import build_snapshots
from studentpred.replica import Experiment, design_splits, pop_all, pop_frontiers, pop_opus, run


def _en():
    return pd.DataFrame({"registration_day": [-10.0, np.nan, 30.0, -5.0, -5.0, -5.0],
                         "unregistration_day": [np.nan, np.nan, np.nan, 20.0, 28.0, 40.0]})


def test_population_rules_match_the_papers_definitions():
    en = _en()
    # OPUS at day 28: drop unregistered <= 28 and registered after 28; a missing registration counts as registered
    assert pop_opus(en, 28).tolist() == [True, True, False, False, False, True]
    # Frontiers 'before day 28' (cut-off 27): keeps late registrants and the day-28 unregistration
    assert pop_frontiers(en, 27).tolist() == [True, True, True, False, True, True]
    assert pop_all(en, 28).all()


def test_build_snapshots_defaults_unchanged_and_overrides_apply(settings):
    b = make_bundle(settings)
    a = build_snapshots(b, settings, 4).enrollment
    same = build_snapshots(b, settings, 4, cutoff=27).enrollment  # week 4 = day 27
    pd.testing.assert_frame_equal(a, same)
    later = build_snapshots(b, settings, 4, cutoff=34).enrollment
    assert not later[["lms_total"]].equals(a[["lms_total"]].reindex(later.index))  # one more week of evidence
    only_first = build_snapshots(b, settings, 4, population=lambda en, c: en.index.to_series() < 10).enrollment
    assert len(only_first) <= 10


def _E(n_students=60, per=3, seed=0):
    r = np.random.default_rng(seed)
    rows = [{"student_id": f"s{i}", "term_id": ["2013B", "2013J", "2014B", "2014J"][(i + j) % 4], "y_event_fw": float(r.random() < 0.4)}
            for i in range(n_students) for j in range(per)]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("design", ["cv5", "repeat10", "by_year5"])
def test_grouped_designs_never_put_one_student_on_two_sides(design):
    E = _E()
    seen = 0
    for _, tr, cal, te in design_splits(E, design, ["2013B", "2013J"]):
        seen += 1
        assert not (set(tr) & set(cal) or set(tr) & set(te) or set(cal) & set(te))
        sid = E.student_id.values
        assert not set(sid[tr]) & set(sid[cal])  # calibration is always student-disjoint from training
        if design == "by_year5":
            # year split: students retaking a module in 2014 legitimately appear in both years (Frontiers keeps them)
            assert set(E.term_id.values[te]) <= {"2014B", "2014J"} and set(E.term_id.values[tr]) <= {"2013B", "2013J"}
        else:
            assert not set(sid[te]) & (set(sid[tr]) | set(sid[cal]))
    assert seen == {"cv5": 5, "repeat10": 10, "by_year5": 5}[design]
    if design == "cv5":  # the five test folds cover every row once
        tests = np.concatenate([te for _, _, _, te in design_splits(E, "cv5", [])])
        assert sorted(tests.tolist()) == list(range(len(E)))


@pytest.mark.parametrize("design", ["cv5", "repeat10", "by_year5", "rowsplit5"])
def test_default_seeds_reproduce_phase2_and_fresh_seeds_differ(design):
    E = _E()
    early = ["2013B", "2013J"]
    default = list(design_splits(E, design, early))
    same = list(design_splits(E, design, early, seed=42, offset=0))
    fresh = list(design_splits(E, design, early, seed=2026, offset=2026))
    assert [a[0] for a in default] == [a[0] for a in same]
    assert all(np.array_equal(a[i], b[i]) for a, b in zip(default, same, strict=True) for i in (1, 2, 3))
    assert len(fresh) == len(default)
    assert any(not np.array_equal(a[1], b[1]) for a, b in zip(default, fresh, strict=True))  # different training rows


def test_row_level_design_is_disjoint_by_row_only():
    E = _E()
    for _, tr, cal, te in design_splits(E, "rowsplit5", []):
        assert len(set(tr) | set(cal) | set(te)) == len(E) and not set(tr) & set(te)


def test_daily_activity_keeps_days_and_counts_active_days(tmp_path):
    from studentpred.adapters.oulad import _daily_activity
    pd.DataFrame({"code_module": ["AAA"] * 4, "code_presentation": ["2013J"] * 4, "id_student": [1, 1, 1, 1],
                  "id_site": [10, 11, 10, 10], "date": [-3, 5, 5, 70], "sum_click": [2, 3, 4, 9]}).to_csv(tmp_path / "studentVle.csv", index=False)
    vle = pd.DataFrame({"id_site": [10, 11], "activity_type": ["quiz", "forumng"]})
    out = _daily_activity(tmp_path, vle, {"1_AAA_2013J"}, max_day=60)
    clicks = out[out.subtype != "_active_days"]
    assert sorted(out.day.unique().tolist()) == [-3.0, 5.0]  # day 70 is beyond max_day
    assert clicks[(clicks.day == 5) & (clicks.subtype == "quiz")].value.item() == 4
    assert out[out.subtype == "_active_days"].value.tolist() == [1.0, 1.0]


def test_small_synthetic_replica_run(tmp_path, settings):
    s = settings.model_copy(update={"model": settings.model.model_copy(update={"tuning": "none"})})
    b = make_bundle(s, n_students=220, n_terms=4, n_courses=4, seed=5)
    en = b.tables["enrollments"].assign(unregistration_day=lambda d: d.withdrawal_day)
    b = dataclasses.replace(b, tables={**b.tables, "enrollments": en})
    ex = Experiment("t", "synthetic check", (28,), -1, pop_frontiers, "repeat10", policies=("ours",))
    out = run(s, bundle=b, experiments=[ex], n_splits=2, out_root=tmp_path, log=lambda *a: None)
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    e = r["experiments"][0]
    assert e["cutoff_day"] == 27 and e["rows"] > 0
    summ = e["policies"]["ours"]["summary"]["selected"]["roc_auc"]
    assert summ["n_splits"] == 2 and 0.0 <= summ["mean"] <= 1.0
    assert (out / "RESULTS.md").read_text(encoding="utf-8").startswith("# OULAD literature replica")
    # every split's test predictions are saved (not in the JSON), and they reproduce the reported metric
    assert "_test_predictions" not in json.dumps(r)
    p = pd.read_parquet(out / "predictions_t_day28_ours.parquet")
    assert p.split.nunique() == 2 and set(p.columns) >= {"row", "student_id", "y", "p_selected", "split"}
    from sklearn.metrics import roc_auc_score
    per = [roc_auc_score(d.y, d.p_selected) for _, d in p.groupby("split", sort=False)]
    assert abs(float(np.mean(per)) - summ["mean"]) < 1e-12
