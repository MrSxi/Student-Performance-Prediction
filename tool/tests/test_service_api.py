"""Prediction service and API integration tests on a tiny SYNTHETIC model (fixture results are never
reported as performance)."""

import io
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from studentpred.api import create_app
from studentpred.batch import KEY_REQUIRED, parse_and_validate
from studentpred.features import build_snapshots
from studentpred.service import PredictionService


@pytest.fixture()
def svc(trained):
    return PredictionService(trained["artifact"], trained["settings"])


@pytest.fixture()
def snap(trained):
    return build_snapshots(trained["bundle"], trained["settings"], 8).enrollment


def test_artifact_contents(trained):
    art = trained["artifact"]
    for f in ("manifest.json", "evaluation.json", "MODEL_CARD.md", "predictions.parquet", "snapshots.parquet"):
        assert (art / f).exists(), f
    man = json.loads((art / "manifest.json").read_text())
    assert man["is_synthetic"] and man["split"]["test"] == ["SYN-T4"]
    ev = json.loads((art / "evaluation.json").read_text())
    for k in ("0", "4", "8", "12", "16"):
        heads = ev["checkpoints"][k]["heads"]
        assert {"risk_fw", "letter", "term_gpa", "risk_gpa"} <= set(heads)
        for he in heads.values():
            assert he["selected_model"] in ("B0", "B1", "C1", "E1", "E2")
            # risk heads also report E1 (average of B1 and C1); grade and regression heads keep the three-model ladder
            assert set(he["models"]) == ({"B0", "B1", "C1", "E1", "E2"} if he["kind"] == "risk" else {"B0", "B1", "C1"})
            assert {"train", "calibration", "test"} <= set(he["models"]["B0"])
    assert "SYNTHETIC SAMPLE DATA" in (art / "MODEL_CARD.md").read_text()


def test_prediction_record_shape(svc, snap):
    recs = svc.predict(snap.head(40), 8, explain=True)
    r = recs[0]
    assert r["checkpoint"] == 8 and r["model_version"] == svc.version and "SYNTHETIC" in r["validation_scope"]
    rk = r["outputs"]["risk_fw"]
    assert rk["status"] == "ok" and 0 <= rk["probability"] <= 1 and rk["tier"]
    assert "withdrawal period closed" in rk["event_definition"]  # week 8 = configured deadline
    lt = r["outputs"]["letter"]
    assert abs(sum(lt["probabilities"].values()) - 1) < 1e-6 and lt["scale"][0] == "F"
    assert "calibration" in lt  # says whether the grade probabilities were temperature-scaled
    gp = r["outputs"]["term_gpa"]
    assert gp["status"] == "ok" and gp["interval"][0] <= gp["value"] <= gp["interval"][1]
    assert r["outputs"]["score_proxy"]["status"] == "unsupported"
    assert rk["top_factors"] and {"label", "controllable", "direction"} <= set(rk["top_factors"][0])


def test_insufficient_history_returns_baseline(svc, trained):
    s0 = build_snapshots(trained["bundle"], trained["settings"], 0).enrollment
    flagged = s0[s0.insufficient_history]
    assert len(flagged)
    r = svc.predict(flagged.head(3), 0)[0]
    assert r["outputs"]["risk_fw"]["status"] == "insufficient_history"
    assert "probability" not in r["outputs"]["risk_fw"] and "course_baseline_probability" in r["outputs"]["risk_fw"]


def test_disabled_switch(trained, snap):
    s = trained["settings"].model_copy(update={"predictions_enabled": False})
    r = PredictionService(trained["artifact"], s).predict(snap.head(2), 8)[0]
    assert all(o["status"] == "disabled" for o in r["outputs"].values())


def test_missing_and_out_of_range_warnings(svc, snap):
    d = snap.head(5).drop(columns=["att_rate"]).copy()
    d.loc[d.index[0], "lms_total"] = 1e7
    recs = svc.predict(d, 8)
    assert any("absent from the input" in w for w in recs[0]["warnings"])
    assert any("outside the range" in w for w in recs[0]["warnings"])


def test_batch_validation_errors(svc, snap):
    rep, _ = parse_and_validate(b"", svc)
    assert not rep.ok and "empty" in rep.errors[0]
    rep, _ = parse_and_validate(b"a,b\n1,2\n", svc)
    assert not rep.ok and "Missing required column" in rep.errors[0]
    bad = snap.head(5).copy()
    bad["dataset_id"] = "oulad"
    rep, _ = parse_and_validate(bad.to_csv(index=False).encode(), svc)
    assert not rep.ok and any("never mixed" in e for e in rep.errors)
    dup = pd.concat([snap.head(3), snap.head(1)])
    rep, _ = parse_and_validate(dup.to_csv(index=False).encode(), svc)
    assert any("duplicate" in e for e in rep.errors)
    wrongck = snap.head(3).assign(checkpoint=5)
    rep, _ = parse_and_validate(wrongck.to_csv(index=False).encode(), svc)
    assert any("checkpoint must be one of" in e for e in rep.errors)
    nonnum = snap.head(3).astype({"lms_total": object})
    nonnum.loc[nonnum.index[0], "lms_total"] = "lots"
    rep, _ = parse_and_validate(nonnum.to_csv(index=False).encode(), svc)
    assert any("non-numeric" in e for e in rep.errors)
    for e in rep.errors:
        for sid in snap.head(3).student_id:
            assert sid not in e  # messages never echo identifiers


@pytest.fixture()
def client(trained, settings_file):
    return TestClient(create_app(settings_path=settings_file, artifact_root=trained["root"]))


def test_api_flow_upload_to_download(client, snap):
    st = client.get("/api/status").json()
    assert st["mode"] == "sample" and st["model"]["is_synthetic"] and st["model"]["targets"]["score_proxy"]["enabled"] is False
    co = client.post("/api/cohort", json={"checkpoint": 8}).json()
    assert co["denominator"] > 0 and co["missing_data"]["coursework_recorded"] is True and isinstance(co["risk"]["tier_notes"], list)
    assert co["risk"]["elevated_threshold"] <= co["risk"]["elevated_threshold_configured"]
    assert "alerts" in client.get("/api/evaluation").json()
    assert client.post("/api/cohort", json={"checkpoint": 5}).status_code == 422
    csv = snap.head(30).drop(columns=[c for c in snap.columns if c.startswith("y_")]).to_csv(index=False).encode()
    v = client.post("/api/batch/validate", files={"file": ("week8.csv", io.BytesIO(csv), "text/csv")}).json()
    assert v["report"]["ok"] and v["token"]
    sc = client.post("/api/batch/score", json={"token": v["token"]}).json()
    assert sc["summary"]["rows"] == 30
    dl = client.post("/api/batch/download", json={"token": sc["download_token"]})
    assert dl.status_code == 200 and dl.text.splitlines()[0].startswith("enrollment_id")
    out = pd.read_csv(io.StringIO(dl.text))
    assert len(out) == 30 and out.risk_probability.between(0, 1).all()
    assert client.post("/api/batch/score", json={"token": "nope"}).status_code == 404


def test_api_student_lookup_is_post_only(client):
    ids = client.post("/api/students/search", json={"query": "S1"}).json()["student_ids"]
    assert ids
    r = client.post("/api/student", json={"student_id": ids[0]})
    assert r.status_code == 200 and r.json()["courses"]
    assert client.get(f"/api/student/{ids[0]}").status_code in (404, 405)
    assert client.post("/api/student", json={"student_id": "does-not-exist"}).status_code == 404
    # every check-in carries the plain-language reading used by the Actions box and the PDF report
    t = r.json()["courses"][0]["trajectory"][-1]
    assert {"level", "helping", "concerns", "actions"} <= set(t["advice"]) and t["advice"]["actions"]


def test_api_student_report_pdf(client):
    sid = client.post("/api/students/search", json={"query": ""}).json()["student_ids"][0]
    course = client.post("/api/student", json={"student_id": sid}).json()["courses"][0]
    r = client.post("/api/student/report", json={"student_id": sid, "weeks": {course["enrollment_id"]: 4}})
    assert r.status_code == 200 and r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith('attachment; filename="student-report-') and r.content.startswith(b"%PDF")
    assert client.get("/api/student/report").status_code in (404, 405)  # identifiers only travel in POST bodies
    assert client.post("/api/student/report", json={"student_id": "does-not-exist"}).status_code == 404


def test_api_settings_validation_and_audit(client):
    cur = client.get("/api/settings").json()["settings"]
    bad = json.loads(json.dumps(cur))
    bad["calendar"]["checkpoints"] = [8, 4]
    r = client.put("/api/settings", json={"settings": bad, "reason": "test bad"})
    assert r.status_code == 422 and r.json()["errors"]
    good = json.loads(json.dumps(cur))
    good["risk"]["elevated_threshold"] = 0.35
    r = client.put("/api/settings", json={"settings": good, "reason": "advisors asked for a higher threshold"})
    assert r.status_code == 200 and r.json()["saved"]
    audit = client.get("/api/settings").json()["audit"]
    assert audit[0]["reason"].startswith("advisors") and audit[0]["changes"]
    off = json.loads(json.dumps(good))
    off["predictions_enabled"] = False
    client.put("/api/settings", json={"settings": off, "reason": "pause predictions"})
    assert client.get("/api/status").json()["model"]["disabled_reason"]


def test_api_evaluation_features_card(client):
    ev = client.get("/api/evaluation").json()
    assert ev["evaluation"]["is_synthetic"]
    f = client.get("/api/features").json()
    assert any(x["name"] == "cw_score_on_due" and x["controllable"] for x in f["features"])
    assert "final exam scores" in f["excluded"]
    assert client.get("/api/model-card").text.startswith("# Model card")
    assert client.get("/").status_code == 200


def test_template_has_keys(client):
    t = client.get("/api/batch/template").text
    for k in KEY_REQUIRED:
        assert k in t.split(",") or k in t


def test_unknown_artifact_gives_clear_error(tmp_path, settings_file):
    c = TestClient(create_app(settings_path=settings_file, artifact_root=tmp_path))
    r = c.post("/api/cohort", json={"checkpoint": 8})
    assert r.status_code == 409 and "train" in r.json()["detail"]
    assert np.isfinite(1)


def test_api_switches_to_newer_artifact(trained, settings_file, tmp_path):
    # a running server should serve a model trained after it started, without a restart
    import shutil
    root = tmp_path / "arts"
    shutil.copytree(trained["root"], root)
    base = root / "synthetic"
    old = trained["artifact"].name
    client = TestClient(create_app(settings_path=settings_file, artifact_root=root))
    assert client.get("/api/status").json()["model"]["artifact_version"] == old
    new = "synthetic-29991231T000000Z"
    shutil.copytree(base / old, base / new)
    man = json.loads((base / new / "manifest.json").read_text())
    man["artifact_version"] = new
    (base / new / "manifest.json").write_text(json.dumps(man))
    (base / "LATEST").write_text(new)
    assert client.get("/api/status").json()["model"]["artifact_version"] == new


def test_no_skill_head_withholds_individual_predictions(trained, snap):
    svc = PredictionService(trained["artifact"], trained["settings"])
    svc.manifest["heads"]["risk_fw_w8"]["no_skill"] = True
    svc.manifest["heads"]["letter_w8"]["no_skill"] = True
    r = svc.predict(snap.head(5), 8)[0]
    rk = r["outputs"]["risk_fw"]
    assert rk["status"] == "no_signal" and "probability" not in rk and "tier" not in rk and "course_baseline_probability" in rk
    assert r["outputs"]["letter"]["status"] == "no_signal" and r["outputs"]["letter"]["model"] == "B0 course baseline"


def test_event_definition_follows_training_deadline(trained, snap):
    s = trained["settings"].model_copy(deep=True)
    s.calendar.withdrawal_deadline_week = 12
    svc = PredictionService(trained["artifact"], s)
    r = svc.predict(snap.head(2), 8)[0]
    assert "closed at the end of week 8" in r["outputs"]["risk_fw"]["event_definition"]
    assert any("withdrawal deadline changed after training" in w for w in r["warnings"])


def test_letter_probabilities_flag_possible_withdrawal(trained):
    svc = PredictionService(trained["artifact"], trained["settings"])
    s4 = build_snapshots(trained["bundle"], trained["settings"], 4).enrollment
    s8 = build_snapshots(trained["bundle"], trained["settings"], 8).enrollment
    assert "conditional_note" in svc.predict(s4.head(2), 4)[0]["outputs"]["letter"]  # a W is still possible after week 4
    assert "conditional_note" not in svc.predict(s8.head(2), 8)[0]["outputs"]["letter"]  # deadline: end of week 8


def test_week0_gpa_returns_labelled_baseline(trained):
    svc = PredictionService(trained["artifact"], trained["settings"])
    s0 = build_snapshots(trained["bundle"], trained["settings"], 0).enrollment
    flagged = s0[s0.insufficient_history]
    gp = svc.predict(flagged.head(1), 0)[0]["outputs"]["term_gpa"]
    assert gp["status"] == "insufficient_history" and gp["value"] is None and 0 <= gp["baseline_value"] <= 4


def test_batch_recomputes_history_flag_and_percentiles(svc, trained):
    s0 = build_snapshots(trained["bundle"], trained["settings"], 0).enrollment
    rows = s0[s0.insufficient_history].head(3).assign(insufficient_history=False)
    rep, df = parse_and_validate(rows.drop(columns=[c for c in rows.columns if c.startswith("y_")]).to_csv(index=False).encode(), svc)
    assert rep.ok and df.insufficient_history.all() and any("course baselines" in w for w in rep.warnings)
    s8 = build_snapshots(trained["bundle"], trained["settings"], 8).enrollment.head(20)
    rep, df = parse_and_validate(s8.drop(columns=["lms_total_pct", "lms_last2w_pct"]).to_csv(index=False).encode(), svc)
    assert rep.ok and df.lms_total_pct.between(0, 1).all() and any("percentile" in w for w in rep.warnings)
    assert any("n_withdrawn_to_date" in w for w in rep.warnings)


def test_evaluation_reports_history_breakdown_and_coherence(trained):
    ev = json.loads((trained["artifact"] / "evaluation.json").read_text())
    ck = ev["checkpoints"]["8"]
    assert {"new_students", "returning_students"} <= set(ck["heads"]["risk_fw"]["test_by_student_history"])
    assert ck["heads"]["risk_fw"]["eligible_models"] and "no_skill" in ck["heads"]["risk_fw"]
    assert "mean_abs_difference" in ck["coherence"] or "note" in ck["coherence"]
    assert ev["test_term_status"] == "development"


def test_training_skips_head_with_one_outcome_class(settings, tmp_path):
    """Training must not crash when a checkpoint's training terms contain a single outcome class."""
    from conftest import make_bundle
    from studentpred.training import train
    s = settings.model_copy(update={"model": settings.model.model_copy(update={"tuning": "none", "bootstrap_resamples": 0})})
    b = make_bundle(s, n_students=120, n_terms=4, n_courses=4, seed=9)
    en = b.tables["enrollments"]
    offs = b.tables["offerings"]
    first_terms = set(offs[offs.term_id.isin(["SYN-T1", "SYN-T2"])].offering_id)
    m = en.offering_id.isin(first_terms)
    en.loc[m, "outcome_label"] = "A"
    en.loc[m, "withdrawal_day"] = np.nan
    art = train("synthetic", s, bundle=b, out_root=tmp_path, checkpoints=[8], log=lambda *a: None, course_transfer=False)
    ck = json.loads((art / "evaluation.json").read_text())["checkpoints"]["8"]
    assert "risk_fw" in ck["skipped_heads"] and "risk_fw" not in ck["heads"]
    r = PredictionService(art, s).predict(build_snapshots(b, s, 8).enrollment.head(2), 8)[0]
    assert r["outputs"]["risk_fw"]["status"] == "no_model"


def test_class_view_reports_accuracy_for_each_selection(client):
    f = client.get("/api/filters").json()
    r = client.post("/api/cohort", json={"checkpoint": 8, "term_id": f["default_term"], "course_id": "all"}).json()
    groups = {g["key"]: g for g in r["accuracy"]["groups"]}
    assert {"risk", "grades", "gpa"} <= set(groups) and "after the term" in r["accuracy"]["note"]
    for g in groups.values():
        assert g["verdict"] and g["comment"]  # every group explains its result in plain words
        for m in g["metrics"]:
            assert m["label"] and m["value"] and m["meaning"]
    risk = groups["risk"]
    assert risk["verdict"] != "Not enough data" and any(m["label"].startswith("Ranking") for m in risk["metrics"])
    # one small course: still answers, and says when there is too little data instead of showing unstable numbers
    one = client.post("/api/cohort", json={"checkpoint": 8, "term_id": f["default_term"], "course_id": f["courses"][0]}).json()
    for g in one["accuracy"]["groups"]:
        assert g["comment"] and (g["metrics"] or "can't be measured" in g["comment"] or "nothing personal" in g["comment"])


def test_grade_rule_recorded_and_served(trained):
    man = json.loads((trained["artifact"] / "manifest.json").read_text())
    gr = man["grade_summary_rule"]
    assert gr["rule"] in ("argmax", "median", "expected") and set(gr["calibration_mean_qwk"]) == {"argmax", "median", "expected"}
    ev = json.loads((trained["artifact"] / "evaluation.json").read_text())
    for ck in ev["checkpoints"].values():
        if "letter" in ck["heads"]:
            assert ck["heads"]["letter"]["grade_rule"] == gr["rule"]
    from studentpred.service import PredictionService
    svc = PredictionService(trained["artifact"], trained["settings"])
    snaps = pd.read_parquet(trained["artifact"] / "snapshots.parquet")
    rec = svc.predict(snaps[snaps.checkpoint == 8].head(3), 8)[0]["outputs"]["letter"]
    if rec.get("status") == "ok":
        assert rec["predicted_grade"] in svc.labels and rec["grade_rule"] == gr["rule"]
