"""Advisor review of the suggested actions: accept/reject each one, add their own, and the PDF uses the agreed list."""

from __future__ import annotations

import json
import re
import zlib

import pytest
from fastapi.testclient import TestClient

from studentpred.api import create_app
from studentpred.reviews import ReviewStore, action_key, apply_review


def test_store_round_trip_keeps_history(tmp_path):
    s = ReviewStore(tmp_path / "advisor", "synthetic")
    s.save("S1", "T1", "e1", 8, "Dr Advisor", {"plan-a-check-in": "accepted", "share-help": "rejected"},
           notes={"share-help": "Already done"}, manual=[{"title": "Call the student", "detail": "Monday"}])
    s.save("S1", "T1", "e1", 8, "Dr Advisor", {"plan-a-check-in": "accepted", "share-help": "pending"})
    r = s.get("S1", "T1")["e1|8"]
    assert r["decisions"]["share-help"]["status"] == "pending" and r["manual"] == [] and r["reviewed_by"] == "Dr Advisor"
    assert len(s.log.read_text(encoding="utf-8").splitlines()) == 2  # every save is kept in the history
    with pytest.raises(ValueError):
        s.save("S1", "T1", "e1", 8, "X Y", {"a": "maybe"})


def test_apply_review_marks_decisions_and_appends_manual_actions():
    acts = [{"key": action_key("Plan a check-in"), "title": "Plan a check-in", "kind": "support"},
            {"key": "share-help", "title": "Share help", "kind": "support"}]
    out, meta = apply_review(acts, None)
    assert {a["status"] for a in out} == {"pending"} and meta is None
    review = {"reviewed_by": "A B", "reviewed_at": "2026-11-09T10:00:00+00:00",
              "decisions": {"plan-a-check-in": {"status": "accepted"}, "share-help": {"status": "rejected"}},
              "manual": [{"id": "x1", "title": "Call the student", "detail": ""}]}
    out, meta = apply_review(acts, review)
    assert [a["status"] for a in out] == ["accepted", "rejected", "accepted"] and out[-1]["manual"] and meta["reviewed_by"] == "A B"


def _pdf_text(pdf: bytes) -> str:
    raw = "".join(zlib.decompress(m.group(1)).decode("latin-1") for m in re.finditer(rb"stream\n(.*?)\nendstream", pdf, re.S))
    return " ".join(re.findall(r"\(((?:[^()\\]|\\.)*)\) Tj", raw))


def test_review_api_and_report(trained, settings_file):
    client = TestClient(create_app(settings_path=settings_file, artifact_root=trained["root"]))
    sid = client.post("/api/students/search", json={"query": ""}).json()["student_ids"][0]
    d = client.post("/api/student", json={"student_id": sid}).json()
    assert d["reviews"] == {}
    course = d["courses"][0]
    week = next(t for t in course["trajectory"] if t["advice"]["actions"])
    acts = week["advice"]["actions"]
    body = {"student_id": sid, "term_id": d["term_id"], "enrollment_id": str(course["enrollment_id"]), "checkpoint": week["checkpoint"],
            "reviewed_by": "Test Advisor", "decisions": {acts[0]["key"]: "rejected"},
            "manual": [{"title": "Meet the student on campus", "detail": "Bring the study plan."}]}
    r = client.post("/api/student/review", json=body)
    assert r.status_code == 200 and r.json()["review"]["manual"][0]["title"] == "Meet the student on campus"
    d2 = client.post("/api/student", json={"student_id": sid}).json()
    assert f"{course['enrollment_id']}|{week['checkpoint']}" in d2["reviews"]
    # the PDF uses the agreed list: the rejected suggestion is gone and the advisor's action is in
    pdf = client.post("/api/student/report", json={"student_id": sid, "weeks": {str(course["enrollment_id"]): week["checkpoint"]}}).content
    text = _pdf_text(pdf)
    assert "Agreed next steps" in text and "Meet the student on campus" in text and "Reviewed by Test Advisor" in text
    steps = text.split("Agreed next steps", 1)[1].split("How to read this report", 1)[0]
    steps = re.split(r"Course \S+ +Check-in at week", steps)[0]  # only the reviewed course (a student can have several)
    assert acts[0]["title"] not in steps and "Meet the student on campus" in steps
    # validation: unknown action keys, unsigned reviews, GET
    bad = client.post("/api/student/review", json={**body, "decisions": {"made-up-action": "accepted"}})
    assert bad.status_code == 422
    assert client.post("/api/student/review", json={**body, "reviewed_by": ""}).status_code == 422
    assert client.get("/api/student/review").status_code in (404, 405)
    assert json.loads((settings_file.parent / "advisor" / "reviews_synthetic.json").read_text(encoding="utf-8"))
