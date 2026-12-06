# Phase 3 results: where the remaining gaps come from (5 Nov 2026)

* **Plan:** `PHASE3_PLAN.md`, written before the run.
* **Raw results:** `PHASE3_DIAGNOSTICS.json`.
* **Script:** `Model/experiments/phase3_diagnostics.py` (21 min).

**Development data only.** Every number below comes from the calibration parts of the OPUS 5-fold design (the test folds were never scored), or from a 2013B → 2013J shift inside the training years. Nothing from Phase 2's test folds or from 2014 was used.

**Leakage check: passed** at days 14, 28 and 56. Every new feature was unchanged when all data after the cut-off was deleted, and unchanged when every post-cut-off value was altered.

## Effect of each information source (development ROC-AUC change vs the deployed features; mean, folds improved of 5)

| Diagnostic | Day 14 (E1 / C1) | Day 28 (E1 / C1) | Day 56 (E1 / C1) | Meets the Phase 4 bar? (≥ +0.003, ≥ 4/5 folds) |
|---|---|---|---|---|
| D1: protected attributes (benchmark only) | +0.0070 / +0.0069 (5/5) | +0.0029 / +0.0019 | +0.0028 / +0.0031 | (not adoptable: the tool does not use them) |
| D2a: existing richer weekly features | +0.0004 / +0.0002 | +0.0026 / +0.0001 (B1 +0.0089) | +0.0026 / +0.0028 | no; just below the bar at 28 and 56, and it lifts B1 strongly |
| D2b: day-level click detail | +0.0004 / -0.0003 | +0.0012 / +0.0008 | +0.0008 / +0.0011 | **no**, at any day |
| D3: fuller assessment information | +0.0029 / **+0.0032** (5/5) | **+0.0042** / **+0.0032** (5/5) | **+0.0045** / **+0.0031** (5/5) | **yes**, at all three days |
| D-all: D2a + D2b + D3 | **+0.0035** / **+0.0035** (5/5) | **+0.0074** / **+0.0048** (5/5) | **+0.0066** / **+0.0055** (5/5) | **yes**, at all three days |

Base development AUC (E1): 0.743 (day 14), 0.788 (day 28), 0.835 (day 56).

* **D4, one model per module vs one pooled model:** per-module models are clearly **worse** (development AUC 0.715 vs 0.735 at day 14, 0.767 vs 0.785 at day 28, 0.812 vs 0.829 at day 56). Module differences are already handled by the pooled model. About 0.015-0.02 of pooled AUC comes from differences between modules (within-module AUC: 0.715 / 0.765 / 0.815).
* **D5, term shift inside 2013 (train 2013B, validate 2013J):**

  | Feature set | B1 | C1 | RF | E1 | E2 |
  |---|---|---|---|---|---|
  | base | 0.720 | 0.682 | 0.683 | 0.734 | 0.734 |
  | + daily | 0.722 | 0.682 | 0.683 | 0.735 | 0.735 |
  | + assessment | 0.717 | 0.681 | 0.683 | 0.729 | 0.730 |
  | all new | 0.716 | 0.681 | 0.678 | 0.727 | 0.727 |

  E1 and E2 were calibrated on 2013J itself here, so they are optimistic, equally for both.

## What this explains

1. **Day-14 gap (-0.009 without demographics):**
   * about 0.007 of it is the demographics OPUS uses, which the tool will not use;
   * fuller assessment information would recover about 0.003-0.0035;
   * expect a residual gap of about -0.005 without protected attributes.

   Day-level click detail does not help. At day 14, OULAD's daily clicks hold no more than its weekly totals already do.
2. **Days 28 and 56 (ties within about 0.003-0.006):**
   * the assessment information (+0.004) and the combined set (+0.007) are each about as large as, or larger than, the remaining gaps;
   * at day 28 the combined set adds **more than the protected attributes do** (+0.0074 vs +0.0029).

   These are the most likely places to turn a tie into a win in Phase 4.
3. **The assessment gap is a definition difference.** Our features count only coursework already *due* by the cut-off. The studies use every submission made by the cut-off, including items handed in early, and per-kind scores (computer-marked quiz results are the strongest single signal: correlation -0.31 at day 14, -0.44 at day 28).
4. **Drift risk.** Under a term shift, the new assessment features slightly *hurt* (E1 -0.004 to -0.006). This matches Frontiers' own finding that the low-score signal drifts between 2013 and 2014. Any feature adopted in Phase 4 needs a drift guardrail. Otherwise a gain on random splits could become a loss on the 2013 → 2014 split and on the tool's strict term-forward test.
5. **The selection-rule lead from Phase 2 is not supported.** Within 2013, E1 and E2 are equally robust (0.734 / 0.734). The 2014 advantage of E2 seen in Phase 2 was test-year specific. Changing the rule because of it would mean tuning on the test year, so this idea is dropped.
6. **Linear vs tree models under shift.** B1 transfers much better than C1 or RF within 2013 (0.720 vs 0.682), so the averages (E1/E2) are what keep trees safe under shift. That supports keeping the ensembles.

## Phase 4 shortlist (revised from the plan)

| Candidate | Status | Why |
|---|---|---|
| **M2: assessment-level features (D3)** | **run first** | Meets the bar at all three days. Must pass a drift guardrail (2013B → 2013J, and the tool's strict term test), and must be re-checked with the tool's real score-release lags |
| **M2+: combined D-all** (assessment + richer weekly + daily) | **run second** | Largest gain at 28 and 56, but the biggest drift penalty. Test it against M2 alone under the same guardrail |
| M3: learned stacking weights | optional | Ensembles already lead; possible +0.002-0.005. Lower priority |
| M1: day-level click features alone | **dropped** | No development gain at any day |
| M4: sequence model on daily clicks (would need PyTorch) | **dropped** | Daily detail carries no extra signal, so a costly model is not justified |
| M5: per-module models | **dropped** | 0.017-0.020 worse |
| Drift-based change to the selection rule | **dropped** | Not supported by development data |

## Honest expectation for "beat" after Phase 4
* **Day 14 without demographics:** likely still about 0.005 behind (a tie with protected attributes).
* **Days 28 and 56:** a realistic chance of narrow wins, from about +0.004 to +0.007.
* **Frontiers random split:** the margin should grow.
* **Frontiers 2013 → 2014:** at risk from drift. The guardrail decides.
