# Phase 3 plan: where do the remaining gaps come from? (written 5 Nov 2026, before any diagnostic ran)

**Goal:** explain the remaining gaps from Phase 2 and pick which Phase 4 experiments are worth running. No model is changed in this phase.

**The remaining gaps** (Phase 2, no protected attributes):
* OPUS day 14: 0.738 vs 0.747, **behind**.
* OPUS days 28 / 42 / 56: -0.006 / -0.006 / -0.003, ties.
* Frontiers 2013 → 2014: tie at 0.750 vs 0.747. The selection rule picked E1, while E2 looked stronger on test.

## Rule for this phase: development data only
Every number used here comes from **development data**, never from the Phase 2 test folds and never from the 2014 test year:
* in the OPUS 5-fold design, each fold's **calibration part** (20% of the training part, grouped by student) is used for scoring, never the test fold;
* the drift diagnostic trains on **2013B** and validates on **2013J**, which is a time shift inside the 2013 training data. 2014 is not touched.

**Fixed model settings.** Tuning is off, so every variant uses the same C1 settings. Scores reported:
* C1's and B1's ROC-AUC on the calibration part (neither model was fitted on it);
* the calibrated E1 and E2. These are slightly optimistic, because the calibrators were fitted on the same rows, but equally so for every variant.

**How effects are reported:** each variant minus the base, paired within each fold. Mean, SD, and the number of folds out of 5 that improve.

## Diagnostics

| ID | Question | Variant tested against the base (deployed OULAD risk features, no protected attributes) |
|---|---|---|
| D1 | How much do protected attributes add? | + gender, region, IMD band, age band, disability (benchmark only) |
| D2a | Do the existing richer weekly features help now that clicks are daily? | + the 10 `RICH_FEATURES` |
| D2b | Does day-level click detail carry new signal? | + first VLE day, pre-start active days, clicks in the last 3 days, active days in the last 7, longest inactive gap, trailing active streak, distinct activity types, clicks per active day |
| D3 | Are assessments under-used? Our features only count items **due** by the cut-off; both studies use every submission made by the cut-off | + submissions by the cut-off (any due date), early submissions of items not yet due, mean score of all visible submissions, score of the first-due item, mean days submitted before the due date, computer-marked (CMA) and tutor-marked (TMA) means, banked flag |
| D-all | Combined | D2a + D2b + D3 |
| D4 | Are module differences a limit? | Pooled LightGBM vs one LightGBM per module (same settings), scored on calibration parts. Also within-module AUC, to see how much of the pooled AUC comes from differences between modules |
| D5 | Which candidate is most robust to a term shift? | Train on 2013B, validate on 2013J: ROC-AUC of B1, C1, RF, E1 and E2 under each feature set |

Checkpoints: OPUS days 14, 28 and 56 (cut-off ≤ day, OPUS population, 5-fold student-grouped CV). D5 uses the Frontiers population with cut-off ≤ 27.

## How the findings feed Phase 4
A feature family goes forward as a Phase 4 candidate if its mean development improvement in C1 or E1 is at least **+0.003 ROC-AUC**, with at least **4 of 5 folds improving**, at the checkpoint it targets. D4 and D5 shape the model and selection experiments (M3 and M5).

Phase 3 adopts nothing. Phase 4 re-tests every candidate with its own pre-registered rule.

## Leakage safeguards for the new features
* Activity and submissions are counted only if they happened on or before the cut-off day.
* Due dates are part of the published course schedule, so they are known in advance.
* Scores count from submission, matching the studies (`on_submission`). If adopted in Phase 4, they will follow the tool's release lags.
* An automated check confirms each new feature is unchanged when every post-cut-off row is removed from the data.
