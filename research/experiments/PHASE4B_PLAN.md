# Phase 4b plan: a paired-evidence feature-set rule for risk heads (written 5 Nov 2026, before any Phase 4b run)

## Why
Phase 4 (`PHASE4_RESULTS.md`) found that assessment detail never reached the tool's fixed +0.01 PR-AUC margin. Exploratory scoring suggested a small but consistent gain, about +0.005 ROC-AUC. A fixed effect-size margin cannot confirm a small gain on a few thousand calibration rows, even when the gain is consistent. A paired test can: it compares both feature sets on the same students.

Honesty note: this rule was designed **after** seeing Phase 4's seed-7 numbers. It is therefore tested only on new data:
* a fresh fold seed (11), which no earlier phase used;
* a term-forward check that Phase 4 did not run.

## The change (one change, defined in advance)
This applies to **risk heads only**. Grade and mark heads keep the current rule and candidates.

1. **Candidates.** All four feature sets:
   * standard;
   * + weekly patterns;
   * + assessment detail;
   * + assessment detail + weekly patterns.
2. **Fitting.** Each set is fitted with the tool's full model ladder. Each picks its own selected model on the calibration rows, exactly as now.
3. **Paired rule.** For each richer set that shows skill:
   * Take the calibrated predictions of its selected model and of the standard set's selected model on the calibration rows.
   * Draw a paired bootstrap by student: 500 resamples, seed 0, the same resampled students for every set.
   * The set **qualifies** if the 5th percentile of its PR-AUC gain over the standard set is above 0 (a one-sided 95% lower bound above zero).
4. **Choice.**
   * Among the qualifying sets, the highest calibration PR-AUC wins.
   * If none qualifies, the standard set is kept.
   * If the standard set itself shows no skill, the best richer set with skill is taken (as now).

## Adoption decision (all of A and B; development data only)

**A. Fresh replica folds.** OPUS population, days 14, 28 and 56, policy "ours". 5 student-grouped folds with **fold seed 11**. Each fold's test part is never touched.
* The calibration part is split by student into choice rows (75%) and score rows (25%, seed 1100 + fold).
* The deployed method (margin rule over standard and + weekly patterns) is compared with the new method (paired rule over all four sets). Both use identical fits.
* The same three Phase 4 criteria apply:
  1. Gain: the mean over the three days is at least +0.003 ROC-AUC (rule-selected model, score rows).
  2. Folds: at least 4 of 5 folds improve on that average.
  3. No harm: no single day is worse by more than 0.002.

**B. Term-forward guard (term drift).** The tool's own OULAD snapshots (deployed adapter, release lags and population), risk head (fail or withdraw), weeks 4, 8, 12 and 16.
* Train on 2013B, choose on 2013J, score on 2014B. 2014B is the tool's calibration term, so this is development data, and the test term 2014J is not touched.
* The fit uses the replica's fitting function: the same model ladder, calibration and selection as training.
* Passes if no week is worse than the deployed method by more than 0.002 ROC-AUC **and** the mean difference over the four weeks is not negative.

## If adopted
* Wire the rule into the tool's risk heads.
* Retrain OULAD, KU Leuven, SED and synthetic.
* Report, as development tests never used for any choice:
  * the strict before/after on identical rows with paired student-cluster intervals (`experiments/final_comparison.py`, baseline = `Model/_rollback/20261105T164834/LATEST_POINTERS.txt`);
  * the Phase 2 replica designs with the new method.

If it is not adopted, the tool stays unchanged and Phase 4 closes with a null result.

## Safeguards
* Backup before changes: `Model/_rollback/20261105T164834` (code and deployed pointers).
* A unit test for the paired rule. The full test suite, ruff and mypy must pass.
* No further rule variants are tried after this run, whatever the outcome.
