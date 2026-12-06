# Phase 4 results: modelling experiments (5 Nov 2026)

Plan: `PHASE4_PLAN.md` (written before any Phase 4 run). Script: `Model/experiments/phase4_decision.py`. Raw output: `PHASE4_DECISION.json` and `PHASE4_DECISION.log`.

## Decision: NOT ADOPTED

The widened candidate pool (adding assessment detail, M2 and M2+) failed the pre-registered adoption rule. The tool keeps its deployed method. No model was retrained, and the deployed artifacts from 28 Oct 2026 stay in place.

| Pre-registered check | Needed | Result | Pass |
|---|---|---|---|
| Gain: widened minus deployed, mean over days 14, 28, 56 | ≥ +0.003 ROC-AUC | +0.0000 | no |
| Folds improving on that average | ≥ 4 of 5 | 0 of 5 | no |
| No harm: worst single day | ≥ -0.002 | +0.0000 | yes |

The data were development data only: 5 student-grouped folds with the new fold seed 7, OPUS population, policy "ours". The fold test parts were never touched. Inside each fold's calibration part, 75% of rows made every choice and 25% (about 1,100 rows) scored the result. The full results table is in `PHASE4_DECISION.json`.

| Day | Deployed pool, mean ROC-AUC | Widened pool, mean ROC-AUC |
|---|---|---|
| 14 | 0.7421 | 0.7421 |
| 28 | 0.7944 | 0.7944 |
| 56 | 0.8220 | 0.8220 |

## Why the result is exactly zero

In all 15 fold-days, both pools chose the **standard** set, with E1 as the selected model. A richer set replaces the standard set only if it beats it by the tool's selection margin (+0.01 PR-AUC on calibration rows). The new sets did improve calibration PR-AUC, but never by that much:

| Candidate set | Calibration PR-AUC gain over standard: mean | Largest | Fold-days reaching +0.01 |
|---|---|---|---|
| + weekly patterns | +0.0033 | +0.0094 | 0 of 15 |
| + assessment detail | +0.0059 | +0.0098 | 0 of 15 |
| + assessment detail + weekly patterns | +0.0064 | +0.0098 | 0 of 15 |

## Exploratory, after the decision (not used for any choice)

This analysis was not pre-registered, so it cannot change the decision. It scores each candidate set on the 25% scoring rows, whatever the rule chose:

| Candidate set, always used | Gain over standard (mean of 3 days) | Folds improving | Day 14 / 28 / 56 |
|---|---|---|---|
| + weekly patterns | +0.0014 | 4 of 5 | -0.0002 / +0.0009 / +0.0035 |
| + assessment detail | +0.0050 | 5 of 5 | +0.0036 / +0.0032 / +0.0082 |
| + assessment detail + weekly patterns | +0.0051 | 5 of 5 | +0.0014 / +0.0042 / +0.0095 |

Reading:
* Assessment detail helps by about +0.005 ROC-AUC on fresh development rows. This agrees with Phase 3 (D3: +0.003 to +0.0045).
* The tool's own rule cannot confirm a gain of this size on about 3,300 calibration rows. The +0.01 PR-AUC margin was built to stop weak evidence from adding complexity, and here it did its job.
* Caution from Phase 3 (D5): under the 2013B → 2013J term drift, assessment detail made E1 worse (0.729 vs 0.734). Always switching it on could therefore hurt in the tool's term-forward use. A choice made on a later calibration term protects against that.

## What the code looks like now

* The **tool** (training and the `benchmark` command) uses the pre-Phase 4 candidates: standard, and standard + weekly patterns (`training.TOOL_FEATURE_SETS`).
  * Verified: with the current code, the candidate sets reproduce the feature lists of every deployed head exactly, column order included, on OULAD (15 heads), KU Leuven, SED and synthetic.
* The assessment-detail features are still computed in snapshots, so the replica can use them (`replicate --pool widened`).
  * Their leakage tests stay in the suite.
  * They appear as extra columns in `snapshots` CSV exports. Batch scoring ignores columns a model does not use.
* Rollback to the exact pre-Phase 4 code: `Model/_rollback/20261105T200145`.
* One detail changed after the decision run. Candidate sets now keep the snapshot's column order, as the tool did before Phase 4. The decision numbers come from the standard set, which already kept that order, so they are unaffected. The exploratory richer-set numbers were computed with the new columns appended at the end.

## Not run, and why

* **Replica with the widened pool, and strict before/after retraining.** The plan reports these to show the effect of an adopted change. No change was adopted, so the deployed method's numbers are still the Phase 2 numbers (`PHASE2_REPLICA.md`) and the 28 Oct strict evaluation.
* **M3 (learned stacking).** It was optional ("only if time allows"). It would face the same +0.01 margin, and E1 already combines B1 and C1.

## Options from here

**Update:** option 1 was run as Phase 4b (`PHASE4B_RESULTS.md`). It was also not adopted: it passed the fresh folds but failed the term-forward guard.

1. **Phase 4b (pre-registered follow-up).** Test one specific change on another fresh fold seed (11), with the same three criteria. One candidate: a feature-set rule judged on paired calibration evidence rather than the fixed +0.01 PR-AUC margin. It must also pass the tool's strict term-forward check, because of the drift caution above.
2. **Phase 5.** Freeze the current method and confirm it on fresh seeds.
