"""Plain-language advice (Actions to help student) and the student PDF report. Inputs are hand-made or SYNTHETIC."""

from __future__ import annotations

import re
import zlib
from datetime import UTC, date, datetime

from studentpred import advice
from studentpred.pdfwriter import Canvas, text_width, wrap
from studentpred.service import TIER_ELEVATED, TIER_HIGH, TIER_LOWER

TECHNICAL = re.compile(r"\b(B0|B1|C1|E1|E2|RF|SHAP|TreeSHAP|calibrat\w*|log-odds|[a-z]+_[a-z_]+|logistic|LightGBM)\b")


def _risk(tier, p=0.4, groups=(("coursework", 0.6), ("lms", 0.3), ("prior", 0.2), ("context", -0.1))):
    return {"status": "ok", "probability": p, "calibrated": True, "tier": tier,
            "top_factors": [{"group": g, "contribution": c} for g, c in groups]}


def _read(risk, row, k=8, withdrawal_open=True):
    pred = {"outputs": {"risk_fw": risk}}
    return advice.read_prediction(pred, row, k, dataset_id="oulad", has_withdrawals=True, next_checkpoint=12,
                                  withdrawal_open=withdrawal_open)


def test_high_risk_with_missing_work_puts_outreach_then_coursework_first():
    row = {"cw_n_due": 4, "cw_n_missing": 2, "cw_score_mean": 48, "lms_days_since_active": 10, "lms_active_week_frac": 0.4,
           "prior_attempts": 1, "studied_credits": 60}
    r = _read(_risk(TIER_HIGH, 0.7), row)
    titles = [a["title"] for a in r["actions"]]
    assert titles[0] == "Reach out this week" and r["actions"][0]["kind"] == "priority"
    assert titles[1] == "Follow up on missing coursework" and "2 items" in r["actions"][1]["detail"]
    assert "Help the student re-engage with the online course" in titles and "10 days" in " ".join(a["detail"] for a in r["actions"])
    assert len(r["actions"]) <= advice.MAX_ACTIONS
    assert r["level"]["name"] == "High" and "about 70 in 100 later failed or withdrew from the course" in r["level"]["sentence"]
    concern = " ".join(x["text"] for x in r["concerns"])
    assert "2 items due so far not handed in" in concern and "repeat attempt" in concern


def test_lower_risk_keeps_routine_contact_and_names_the_next_check_in():
    row = {"cw_n_due": 2, "cw_n_missing": 0, "cw_score_mean": 81, "lms_active_week_frac": 1.0, "lms_last2w_pct": 0.9}
    r = _read(_risk(TIER_LOWER, 0.08, (("coursework", -0.5), ("lms", -0.3))), row)
    assert r["actions"][0]["title"] == "No urgent action needed" and "week 12" in r["actions"][0]["detail"]
    assert r["actions"][-1]["kind"] == "strength"
    helping = " ".join(x["text"] for x in r["helping"])
    assert "both items due so far handed in" in helping and "81 out of 100" in helping and not r["concerns"]


def test_lower_level_suggests_only_a_couple_of_points_the_student_can_act_on():
    row = {"lms_days_since_active": 14, "term_load": 3, "cw_n_due": 1, "cw_n_missing": 1}
    groups = (("course", 0.4), ("lms", 0.3), ("context", 0.2), ("coursework", 0.1), ("prior", 0.05))
    acts = _read(_risk(TIER_LOWER, 0.2, groups), row)["actions"]
    assert acts[0]["title"] == "No urgent action needed" and "worth a mention" in acts[0]["detail"]
    follow = [a["group"] for a in acts[1:]]
    assert follow == ["lms", "coursework"]  # background areas (course, study load, earlier record) are left out
    assert not any("withdraw" in a["title"] for a in acts)


def test_week_zero_and_no_signal_give_one_plain_action_and_no_individual_level():
    r0 = _read({"status": "insufficient_history", "course_baseline_probability": 0.31}, {}, k=0)
    assert [a["title"] for a in r0["actions"]] == ["Welcome the student and point to support early"]
    assert r0["level"]["name"] == "Not available" and "about 31 in 100" in r0["level"]["sentence"]
    rn = _read({"status": "no_signal", "course_baseline_probability": 0.2}, {}, k=4)
    assert rn["actions"][0]["title"] == "Rely on direct contact for now" and not rn["helping"] and not rn["concerns"]


def test_withdrawal_tip_only_while_withdrawal_is_possible():
    row = {"cw_n_due": 2, "cw_n_missing": 0}
    open_ = [a["title"] for a in _read(_risk(TIER_ELEVATED, 0.4, (("course", 0.2),)), row)["actions"]]
    closed = [a["title"] for a in _read(_risk(TIER_ELEVATED, 0.4, (("course", 0.2),)), row, withdrawal_open=False)["actions"]]
    assert any("withdraw" in t for t in open_) and not any("withdraw" in t for t in closed)


def test_wording_has_no_technical_terms_and_ignores_outcome_columns():
    row = {"cw_n_due": 3, "cw_n_missing": 1, "cw_score_mean": 50, "y_event_fw": 1.0, "y_grade_index": 0}
    r = _read(_risk(TIER_ELEVATED), row)
    same = _read(_risk(TIER_ELEVATED), {k: v for k, v in row.items() if not k.startswith("y_")})
    assert r == same  # outcome columns never change the advice
    words = [r["level"]["sentence"]] + [x["text"] for x in r["helping"] + r["concerns"]]
    words += [a[k] for a in r["actions"] for k in ("title", "detail", "because")]
    for w in words:
        assert not TECHNICAL.search(w), w


def test_per_100_wording_at_the_extremes():
    assert advice.per_100(0.001) == "fewer than 1 in 100" and advice.per_100(0.999) == "more than 99 in 100"
    assert advice.per_100(0.384) == "about 38 in 100"
    assert advice.plain_event("kuleuven", False)[1] == "did not pass the course at the first exam attempt"
    assert advice.plain_event("sed", False) == ("fail the course", "failed the course")
    no_activity = advice.reasons([{"group": "lms", "contribution": 0.4}], {"lms_active_week_frac": 0.0, "lms_days_since_active": 56}, 8)[1]
    assert no_activity[0]["text"] == "Online learning activity is lower than expected: no online activity at all so far."


# ------------------------------------------------------------------ PDF writer
def _streams(pdf: bytes) -> str:
    return "".join(zlib.decompress(m.group(1)).decode("latin-1") for m in re.finditer(rb"stream\n(.*?)\nendstream", pdf, re.S))


def test_text_width_uses_helvetica_metrics_and_wrap_fits():
    assert abs(text_width("Hello", 10) - 22.78) < 1e-6  # H 722 + e 556 + l 222 + l 222 + o 556
    assert text_width("Hello", 10, "bold") > text_width("Hello", 10)
    lines = wrap("The level of concern compares the student with past students who had a similar record.", 10, "regular", 120)
    assert len(lines) > 1 and all(text_width(ln, 10) <= 120 for ln in lines)
    assert wrap("x" * 80, 10, "regular", 50)[0] and all(text_width(ln, 10) <= 50 for ln in wrap("x" * 80, 10, "regular", 50))


def test_pdf_structure_is_valid_and_text_is_escaped():
    c = Canvas(title="T (x)")
    c.new_page()
    c.text(50, 60, "Brackets (a) and back\\slash, en dash – and arrow →", 10)
    c.rect(50, 80, 100, 40, fill="#eaf2fd", stroke="#e2e2e7", radius=8)
    c.circle(60, 150, 4, fill="#d70015")
    c.new_page()
    c.line(50, 50, 200, 50, "#000000", dash=(3, 3))
    pdf = c.to_bytes(datetime(2026, 11, 6, tzinfo=UTC))
    assert pdf.startswith(b"%PDF-1.4") and pdf.rstrip().endswith(b"%%EOF") and b"/Count 2" in pdf
    # every xref entry points at the start of its object
    start = int(re.search(rb"startxref\n(\d+)", pdf).group(1))
    entries = re.findall(rb"(\d{10}) 00000 n ", pdf[start:])
    for i, off in enumerate(entries, start=1):
        assert pdf[int(off):].startswith(f"{i} 0 obj".encode())
    body = _streams(pdf)
    assert r"(Brackets \(a\) and back\\slash, en dash \226 and arrow ->) Tj" in body


# ------------------------------------------------------------------ the report itself (SYNTHETIC model)
def test_student_report_is_plain_language(trained):
    from studentpred import dashboard as dash
    from studentpred import report
    from studentpred.service import PredictionService

    svc = PredictionService(trained["artifact"], trained["settings"])
    preds, _, _ = svc.stored()
    sid = preds.student_id.iloc[0]
    d = dash.student_detail(svc, sid, None)
    course = d["courses"][0]
    week = course["trajectory"][1]["checkpoint"]
    pdf = report.student_report(d, svc, {course["enrollment_id"]: week}, prepared=date(2026, 11, 6))
    text = _streams(pdf)
    shown = " ".join(re.findall(r"\(((?:[^()\\]|\\.)*)\) Tj", text))
    assert f"Check-in at week {week}" in shown and "Suggested next steps" in shown and "How to read this report" in shown
    assert "Sample report built from generated data" in shown  # synthetic data is labelled as such
    assert not TECHNICAL.search(shown.replace("2026", "")), TECHNICAL.search(shown)
    assert report.pick_index(course, None) == len(course["trajectory"]) - 1
    assert report.pick_index(course, {course["enrollment_id"]: 999}) == len(course["trajectory"]) - 1
