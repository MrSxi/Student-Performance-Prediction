"""Literature-style benchmark: splits keep students on one side, and a small SYNTHETIC run produces every model and protocol."""

from __future__ import annotations

import json

import pandas as pd

from conftest import make_bundle
from studentpred.benchmark import MODELS, PROTOCOLS, assign_protocol, run, student_partition
from studentpred.features import build_snapshots
from studentpred.splits import split_for


def test_student_partition_is_disjoint_deterministic_and_sized():
    ids = pd.Series([f"S{i}" for i in range(1000)] * 2)
    a = student_partition(ids, {"test": 0.2, "calibration": 0.16, "train": 0.64}, seed=7)
    assert a == student_partition(ids, {"test": 0.2, "calibration": 0.16, "train": 0.64}, seed=7)
    assert len(a) == 1000
    counts = pd.Series(a).value_counts()
    assert counts["test"] == 200 and counts["calibration"] == 160 and counts["train"] == 640


def test_protocols_never_put_one_student_on_two_sides(settings):
    b = make_bundle(settings)
    E = build_snapshots(b, settings, 4).enrollment
    sp = split_for(b.tables["terms"], b.term_split, b.course_split)
    rnd = assign_protocol(E, "random", sp, seed=1)
    assert (E.assign(part=rnd.values).groupby("student_id").part.nunique() == 1).all()
    by_year = assign_protocol(E, "by_year", sp, seed=1)
    later = ~E.term_id.isin(sp.train)
    assert (by_year[later] == "test").all()
    early = E[~later].assign(part=by_year[~later].values)
    assert set(early.part) == {"train", "calibration"}
    assert (early.groupby("student_id").part.nunique() == 1).all()


def test_small_synthetic_run_reports_every_model(tmp_path, settings):
    s = settings.model_copy(update={"model": settings.model.model_copy(update={"tuning": "none"})})
    b = make_bundle(s, n_students=220, n_terms=4, n_courses=4, seed=5)
    out = run("synthetic", s, checkpoints=[4], boots=5, bundle=b, out_root=tmp_path, log=lambda *a: None)
    r = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert {x["protocol"] for x in r["runs"]} == set(PROTOCOLS)
    assert {x["scores"] for x in r["runs"]} == {"release_lag", "on_submission"}
    for x in r["runs"]:
        assert "skipped" not in x, x
        assert set(x["models"]) == set(MODELS)
        for m in x["models"].values():
            assert 0.0 <= m["roc_auc"] <= 1.0 and 0.0 <= m["f1"] <= 1.0
    assert (out / "RESULTS.md").read_text(encoding="utf-8").startswith("# Literature-style benchmark")
