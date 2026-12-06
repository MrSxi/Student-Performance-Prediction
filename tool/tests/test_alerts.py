"""Bold explanations for results that get worse from one week to the next (debug finding K2: SED exact-grade hits fell from
24% to 19% when a different grade model was selected at week 16)."""

from __future__ import annotations

from studentpred import alerts
from studentpred.config import default_settings


class FakeSvc:
    grade_rule = "expected"

    def __init__(self, ev):
        self.evaluation = ev
        self.settings = default_settings()

    def event_definition(self, k):
        return "Final grade F." if k >= 8 else "Final grade F, or a withdrawal."


def _ev(head, models):
    return {"checkpoints": {str(k): {"heads": {head: {"selected_model": m, "feature_set": fs}}} for k, (m, fs) in models.items()}}


def test_week_alert_names_the_model_switch_and_the_trade_off():
    svc = FakeSvc(_ev("letter", {12: ("B1", "standard"), 16: ("C1", "standard")}))
    a = alerts.build(svc, "letter", 16, 12, {"qwk": 0.30, "accuracy": 0.19, "within_one": 0.57},
                     {"qwk": 0.27, "accuracy": 0.24, "within_one": 0.61}, 18000, 18000)
    assert [x["metric"] for x in a] == ["accuracy", "within_one"]
    assert a[0]["headline"].startswith("Exact grade right got worse from week 12 to week 16: 24% then, 19% now")
    assert "B1 at week 12, C1 now" in a[0]["detail"] and "trade-off" in a[0]["detail"] and "probability-weighted" in a[0]["detail"]


def test_same_model_drop_reads_as_variation_in_small_selections_and_as_real_in_large_ones():
    svc = FakeSvc(_ev("letter", {12: ("C1", "standard"), 16: ("C1", "standard")}))
    small = alerts.build(svc, "letter", 16, 12, {"qwk": 0.40}, {"qwk": 0.45}, 300, 310)
    large = alerts.build(svc, "letter", 16, 12, {"qwk": 0.40}, {"qwk": 0.45}, 8000, 8100)
    assert "normal variation" in small[0]["detail"] and "unlikely to be chance" in large[0]["detail"]
    assert alerts.build(svc, "letter", 16, 12, {"qwk": 0.445}, {"qwk": 0.45}, 8000, 8000) == []  # within tolerance


def test_risk_alert_names_an_event_change_and_a_population_change():
    svc = FakeSvc(_ev("risk_fw", {4: ("E1", "standard"), 8: ("E1", "standard")}))
    a = alerts.build(svc, "risk_fw", 8, 4, {"pr_auc": 0.60}, {"pr_auc": 0.66}, 800, 1000)
    assert "outcome itself changes" in a[0]["detail"] and "rows measured changed" in a[0]["detail"]


def test_coverage_is_judged_by_distance_to_the_nominal_level():
    svc = FakeSvc(_ev("letter", {12: ("C1", "standard")}))
    a = alerts.build(svc, "score_proxy", 16, 12, {"coverage": 0.73, "mae": 9.5}, {"coverage": 0.80, "mae": 10.4}, 8000, 8000, nominal=0.8)
    assert a[0]["metric"] == "coverage" and "trade-off" in a[0]["detail"]
    assert alerts.build(svc, "score_proxy", 16, 12, {"coverage": 0.82}, {"coverage": 0.86}, 8000, 8000, nominal=0.8) == []


def test_evaluation_alerts_flag_calibration_slopes_far_from_one():
    ev = {"checkpoints": {"4": {"heads": {"risk_fw": {"selected_model": "E1", "models": {"E1": {"test": {"calibration_slope": 0.68}}}}}}}}
    out = alerts.evaluation_alerts(FakeSvc(ev))
    assert out["4"]["risk_fw"][0]["metric"] == "calibration_slope" and "too spread out" in out["4"]["risk_fw"][0]["detail"]
