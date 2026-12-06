# Phase 4 plan: modelling experiments (written 5 Nov 2026, before any Phase 4 run)

Phase 3 shortlist (`PHASE3_DIAGNOSTICS.md`):
* M2: fuller assessment information;
* M2+: assessment information plus the richer weekly patterns;
* M3: learned stacking, optional.

M1 (daily clicks alone), M4 (sequence model) and M5 (per-module models) were dropped in Phase 3.

## Design principle: the method chooses, not the analyst
Phase 4 adds no hand-picked feature set to any checkpoint. It widens the **candidate pool** of the tool's existing, pre-defined feature-set rule (`training._choose_features`): a richer set replaces the standard set only if its selected model beats the standard set's selected model by the selection margin (risk: +0.01 PR-AUC) on calibration data. Every choice is therefore made automatically on calibration data, per head and per checkpoint:
* on the calibration term in the tool's strict evaluation;
* on each split's calibration part in the literature replica.

The candidate sets are:
1. standard (the deployed set);
2. standard + weekly patterns (already a candidate);
3. **standard + assessment detail** (new: M2);
4. **standard + assessment detail + weekly patterns** (new: M2+).

The rule picks the candidate with the best calibration score among those that beat the standard set by the margin. If none does, the standard set is kept.

**Assessment detail** (from Phase 3 D3, generalised to any dataset):
* submissions made by the cut-off, whatever their due date;
* submissions of items not yet due;
* mean visible score over all those submissions;
* score of the first-due submitted item;
* mean days submitted before the due date;
* the mean visible score for each assessment kind present in the dataset (CMA and TMA in OULAD);
* a flag for any banked result.

Scores count only once released (the tool's release lags). The replica uses "on submission", as the studies do. Final exams are never used.

## Adoption decision (pre-registered; development data only)
The widened pool is adopted only if, on **fresh development data**, all three hold:
1. **Gain:** averaged over OPUS days 14, 28 and 56, the replica method with the widened pool (automatic choice inside each split) beats the deployed method by **≥ +0.003 ROC-AUC** (rule-selected model).
   * Data: the calibration parts of a 5-fold student-grouped OULAD split with a **new fold seed (7)**, which neither Phase 2 nor Phase 3 used.
   * Scored on a held-out 25% of each calibration part that is not used for the feature choice.
2. **Folds:** at least 4 of the 5 folds improve on that average.
3. **No harm:** no single day is worse by more than 0.002.

If it is not adopted, the deployed method stays and Phase 4 reports the null result.

**Drift.** In the tool, term drift is handled by the rule itself, because the tool chooses on a *later term* (the calibration term) than the training terms. In the replica's 2013 → 2014 design, the choice is made inside 2013, as Frontiers did. No threshold is set from the Phase 3 drift numbers.

## Reported after the decision (development tests, never used for any choice)
* The Phase 2 replica designs (same seeds) with the widened pool, compared with Phase 2.
* The tool's strict term-forward evaluation: retrain OULAD, KU Leuven, SED and synthetic, and compare before and after on identical rows with paired student-cluster intervals.

## Safeguards
* Leakage tests extended: early submissions count only if made by the cut-off; their scores count only once released; submissions after the cut-off never count.
* The full test suite, ruff and mypy must pass. Rollback backup taken before changes.
* M3 (stacking) runs only if time allows, under the same adoption rule.
