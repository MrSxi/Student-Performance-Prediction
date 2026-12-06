import pytest
from pydantic import ValidationError

from studentpred.config import (
    Calendar,
    GradeBand,
    GradingScale,
    Settings,
    default_grading_scale,
    read_audit_log,
    save_settings,
)
from studentpred.timeline import cutoff_day, week_of_day, withdrawal_open_after


def test_letter_boundaries():
    g = default_grading_scale()
    assert g.letter_for_pct(100) == "A"
    assert g.letter_for_pct(95) == "A"
    assert g.letter_for_pct(94.99) == "A-"
    assert g.letter_for_pct(60) == "D"
    assert g.letter_for_pct(59.99) == "F"
    assert g.letters_low_to_high[0] == "F" and g.letters_low_to_high[-1] == "A"
    assert g.points_for("B+") == 3.3


def test_grading_scale_rejects_overlap_and_rising_points():
    with pytest.raises(ValidationError):
        GradingScale(bands=[GradeBand(letter="A", min_pct=50, max_pct=100, points=4), GradeBand(letter="F", min_pct=0, max_pct=60, points=0)])
    with pytest.raises(ValidationError):
        GradingScale(bands=[GradeBand(letter="A", min_pct=50, max_pct=100, points=1), GradeBand(letter="F", min_pct=0, max_pct=49.9, points=2)])
    with pytest.raises(ValidationError):
        GradingScale(bands=[GradeBand(letter="A", min_pct=50, max_pct=100, points=4), GradeBand(letter="F", min_pct=10, max_pct=49.9, points=0)])


def test_calendar_validation():
    with pytest.raises(ValidationError):
        Calendar(checkpoints=[4, 0])
    with pytest.raises(ValidationError):
        Calendar(checkpoints=[0, 20])
    assert Calendar().withdrawal_deadline_week == 8


def test_mode_must_match_dataset(settings):
    d = settings.model_dump()
    d["active_dataset"] = "oulad"
    with pytest.raises(ValidationError):
        Settings.model_validate(d)  # sample mode with a public dataset
    d["mode"] = "public"
    assert Settings.model_validate(d).active_dataset == "oulad"


def test_institutional_ready_requires_all_fields(settings):
    s = settings.model_copy(update={"mode": "institutional", "active_dataset": "institutional"}, deep=True)
    assert not s.institutional_ready
    s.institutional.authorized = True
    s.institutional.approval_reference = "ETHICS-1"
    assert not s.institutional_ready
    s.institutional.approved_by = "Committee"
    assert s.institutional_ready


def test_save_settings_requires_reason_and_logs(tmp_path, settings):
    path, audit = tmp_path / "s.json", tmp_path / "a.jsonl"
    path.write_text(settings.model_dump_json(), encoding="utf-8")
    new = settings.model_copy(deep=True)
    new.risk.elevated_threshold = 0.4
    with pytest.raises(ValueError):
        save_settings(new, "  ", path=path, audit_path=audit)
    changes = save_settings(new, "advising team decision", path=path, audit_path=audit)
    assert any(c["path"] == "risk.elevated_threshold" and c["new"] == 0.4 for c in changes)
    log = read_audit_log(audit)
    assert log[0]["reason"] == "advising team decision"


def test_timeline():
    assert cutoff_day(0) == -1 and cutoff_day(4) == 27 and cutoff_day(16) == 111
    assert week_of_day(-3) == 0 and week_of_day(0) == 1 and week_of_day(6) == 1 and week_of_day(7) == 2
    assert withdrawal_open_after(4, 8) and not withdrawal_open_after(8, 8) and not withdrawal_open_after(12, 8)
    assert withdrawal_open_after(12, None)
