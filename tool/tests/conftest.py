"""Shared fixtures. Every dataset used in tests is SYNTHETIC (generated) and tiny; results computed on
these fixtures are never reported as model performance."""

from __future__ import annotations

import json

import pytest

from studentpred.adapters import synthetic
from studentpred.config import default_settings
from studentpred.schema import validate_bundle


@pytest.fixture(scope="session")
def settings():
    return default_settings()


def make_bundle(settings, n_students=150, n_terms=4, n_courses=5, seed=3):
    b = synthetic.build(settings, n_students=n_students, n_terms=n_terms, n_courses=n_courses, seed=seed)
    return validate_bundle(b, settings.grading_scale.letters_low_to_high)


@pytest.fixture()
def bundle(settings):
    return make_bundle(settings)


@pytest.fixture(scope="session")
def trained(tmp_path_factory, settings):
    """A tiny model trained on SYNTHETIC data (no tuning, no bootstrap) for service/API tests."""
    from studentpred.training import train
    s = settings.model_copy(update={"model": settings.model.model_copy(update={"tuning": "none", "bootstrap_resamples": 0})})
    root = tmp_path_factory.mktemp("artifacts")
    b = make_bundle(s, n_students=220, n_terms=4, n_courses=4, seed=5)
    art = train("synthetic", s, bundle=b, out_root=root, log=lambda *a: None, course_transfer=False)
    return {"artifact": art, "root": root, "settings": s, "bundle": b}


@pytest.fixture()
def settings_file(tmp_path, settings):
    p = tmp_path / "settings.json"
    p.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    return p


def load_json(p):
    return json.loads(p.read_text(encoding="utf-8"))
