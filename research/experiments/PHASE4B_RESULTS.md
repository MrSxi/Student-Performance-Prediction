# Phase 4b results: paired-evidence feature-set rule (5 Nov 2026)

Plan: `PHASE4B_PLAN.md` (written before the run). Script: `Model/experiments/phase4b_decision.py`. Raw output: `PHASE4B_DECISION.json` and `PHASE4B_DECISION.log`.

## Decision: NOT ADOPTED

The new rule passed every check on fresh literature-style folds. It failed the term-forward guard, which mirrors how the tool is actually used. The tool stays unchanged, nothing was retrained, and Phase 4 closes here.

| Pre-registered check | Needed | Result | Pass |
|---|---|---|---|
| A. Gain, mean over days 14 / 28 / 56 | ≥ +0.003 ROC-AUC | **+0.0044** | yes |
| A. Folds improving | ≥ 4 of 5 | **5 of 5** | yes |
| A. No day worse than -0.002 | ≥ -0.002 | +0.0006 (day 14) | yes |
| B. No week worse than -0.002 | ≥ -0.002 | **-0.0101** (week 4) | **no** |
| B. Mean over weeks 4-16 not negative | ≥ 0 | **-0.0011** | **no** |

## A. Fresh literature-style folds (fold seed 11, OPUS population, policy "ours")

| Day | Deployed method, mean ROC-AUC | New rule, mean ROC-AUC | Difference |
|---|---|---|---|
| 14 | 0.7334 | 0.7340 | +0.0006 |
| 28 | 0.7871 | 0.7950 | +0.0079 |
| 56 | 0.8436 | 0.8482 | +0.0046 |

The new rule chose:
* assessment detail + weekly patterns in 10 of 15 fold-days;
* the standard set in 4;
* weekly patterns alone in 1.

In these within-term random folds (the design the published studies use), the paired rule works as intended.

## B. Term-forward guard (train 2013B, choose on 2013J, score on 2014B)

| Week | Deployed method | New rule | Set the new rule chose | Difference |
|---|---|---|---|---|
| 4 | 0.7496 | 0.7394 | + assessment detail | **-0.0101** |
| 8 | 0.7916 | 0.7916 | standard | 0.0000 |
| 12 | 0.8547 | 0.8547 | standard | 0.0000 |
| 16 | 0.8751 | 0.8810 | + weekly patterns | +0.0059 |

What went wrong at week 4:
* On 2013J, assessment detail looked clearly better: PR-AUC +0.013, with a paired lower bound of +0.009.
* On the next term, 2014B, the same choice lost 0.010 ROC-AUC.
* That week-4 gain did not carry over to the following term. Even Phase 4's widened pool under the old margin rule would have taken this set at week 4 (+0.013 ≥ +0.01).

## What this means

1. **Assessment detail is a within-term gain, not a cross-term one.** Within one pool of terms (random folds), it adds about +0.004 to +0.006 ROC-AUC, consistently, in Phases 3, 4 and 4b. Across terms, its value at week 4 reversed. Phase 3's drift diagnostic (2013B → 2013J) pointed the same way.
2. **The literature protocols reward something the tool cannot safely use.** Random-split studies would score this feature family higher than it deserves for a tool that predicts next term's students. This is a reason to prefer term-forward evaluation, and it belongs in the write-up (Phase 6).
3. **The tool is unchanged.** Its literature standing remains the Phase 2 result (`PHASE2_REPLICA.md`):
   * ahead of Frontiers' random split;
   * a tie with OPUS at days 28-56 and with Frontiers 2013 → 2014;
   * behind only at OPUS day 14 without demographics.

## Exploratory (after the decision, not used for any choice)

Each set always used, scored on the seed-11 score rows (15 fold-days):

| Candidate set | Mean gain over standard | Fold-days positive |
|---|---|---|
| + weekly patterns | +0.0026 | 12 of 15 |
| + assessment detail | +0.0048 | 13 of 15 |
| + assessment detail + weekly patterns | +0.0064 | 14 of 15 |

## Code state

* The tool's training, benchmark and deployed models are unchanged. The 28 Oct artifacts stay in place.
* The paired rule (`training.choose_feature_set_paired`) is kept as research code with a unit test. The tool never calls it.
* Backup taken before Phase 4b: `Model/_rollback/20261105T164834`.

## Next

As pre-registered, no further rule variants will be tried. The next step is **Phase 5**: freeze the current method and confirm it on fresh seeds.
