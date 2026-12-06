# Phase 5 results: frozen method confirmed on fresh seeds (5 Nov 2026)

**Sources:**
* Plan: `PHASE5_PLAN.md`, written and hashed before any run.
* Freeze record: `PHASE5_FREEZE.json`. After the runs, all 33 frozen files still match their hashes.
* Scripts: `Model/experiments/phase5_confirm.py` and `phase5_retrain.py`.
* Raw output:
  * `PHASE5_CONFIRM.json`
  * `PHASE5_REPLICA.log`
  * `PHASE5_RETRAIN.json` and `.log`
* Replica run: `Model/artifacts/benchmarks/oulad-replica-20261105T173202Z` (fold seed 2026, seed offset 2026).

**Every number here is a development test.** All OULAD rows were seen during development (plan §5).

## Headline

| Comparison | Verdicts |
|---|---|
| Frontiers (Wu et al. 2026), both designs, both policies | **4 WIN** |
| OPUS (Oğul & Balcıoğlu 2026), days 14-56, ROC-AUC and PR-AUC | **10 TIE**, 0 LOSS |
| Fresh seeds vs Phase 2 | every mean within 0.005 |
| Retrain with frozen code vs deployed models | **identical, bit for bit, on all 4 datasets** |

**What the verdicts show:**
* **OPUS:** the tool matches it but does not beat it. Our means are 0.001 to 0.004 below the OPUS cross-validation means, and every interval contains them.
* **Frontiers:** the tool is ahead on both designs. Without protected attributes, it also beats the Frontiers random-split figure that uses them.

## 1. ROC-AUC, like-for-like policy (primary)

Policy "ours" uses no protected attributes. "With protected" adds them, as the published figure does.

| Study and design | Day | Policy | Ours, mean [95% CI] | Published | Verdict |
|---|---|---|---|---|---|
| OPUS, 5-fold CV | 14 | with protected | 0.7454 [0.7390, 0.7519] | 0.747 | TIE |
| OPUS, 5-fold CV | 28 | with protected | 0.7907 [0.7820, 0.7994] | 0.792 | TIE |
| OPUS, 5-fold CV | 42 | with protected | 0.8083 [0.7961, 0.8206] | 0.812 | TIE |
| OPUS, 5-fold CV | 56 | with protected | 0.8327 [0.8282, 0.8371] | 0.835 | TIE |
| OPUS, 5-fold CV | 28 | ours | 0.7858 [0.7762, 0.7954] | 0.778 (held-out test, demographics excluded) | TIE |
| Frontiers, 10 × 80/20 | 28 | ours | 0.7844 [0.7805, 0.7884] | 0.7504 | **WIN** |
| Frontiers, 10 × 80/20 | 28 | with protected | 0.7880 [0.7835, 0.7924] | 0.7747 | **WIN** |
| Frontiers, 2013 → 2014 | 28 | ours | 0.7506 [0.7430, 0.7584] | 0.7090 | **WIN** |
| Frontiers, 2013 → 2014 | 28 | with protected | 0.7566 [0.7490, 0.7643] | 0.7470 | **WIN** |

**Note added in Phase 6, an interpretation only (no verdict changes):** the two Frontiers "ours" targets (0.7504 and 0.7090) come from their behaviour-only models.
* Those models drop all nine background variables, including prior education, previous attempts and credits.
* "Ours" keeps those variables, so these two wins partly reflect information their models did not have.
* The stricter test is §2 (ours against their all-features figures): WIN on the random split, TIE on 2013 → 2014.

**How the 95% intervals were computed:**
* 5-fold CV and the repeated 80/20 split: a t-interval of the mean over splits.
* 2013 → 2014: a student-cluster bootstrap of the 5-seed mean (2000 resamples). This design has one fixed test year.

## 2. No protected attributes vs the with-demographics figures (secondary)

| Study and design | Day | Ours, no protected attributes | Published, with demographics | Verdict |
|---|---|---|---|---|
| OPUS, 5-fold CV | 14 | 0.7377 [0.7283, 0.7471] | 0.747 | TIE (on the edge) |
| OPUS, 5-fold CV | 28 | 0.7858 [0.7762, 0.7954] | 0.792 | TIE |
| OPUS, 5-fold CV | 42 | 0.8048 [0.7904, 0.8193] | 0.812 | TIE |
| OPUS, 5-fold CV | 56 | 0.8307 [0.8258, 0.8355] | 0.835 | TIE |
| Frontiers, 10 × 80/20 | 28 | 0.7844 [0.7805, 0.7884] | 0.7747 | **WIN** |
| Frontiers, 2013 → 2014 | 28 | 0.7506 [0.7430, 0.7584] | 0.7470 | TIE |

**OPUS day 14 is the weakest point.**
* By the rule, it is a tie.
* But the upper bound clears the target by only 0.0001, and the mean is 0.009 below it.
* The write-up should present day 14 as "slightly behind, not shown to differ", not as a match.

## 3. PR-AUC (OPUS only, since Frontiers reports none)

| Day | Policy | Ours, mean [95% CI] | OPUS | Verdict |
|---|---|---|---|---|
| 14 | with protected | 0.7089 [0.6995, 0.7183] | 0.713 | TIE |
| 28 | with protected | 0.7687 [0.7586, 0.7787] | 0.772 | TIE |
| 42 | with protected | 0.7845 [0.7726, 0.7963] | 0.791 | TIE |
| 56 | with protected | 0.8108 [0.8003, 0.8214] | 0.816 | TIE |
| 28 | ours | 0.7638 [0.7537, 0.7739] | 0.760 | TIE |

## 4. Calibration (not reported by either study)

| Study and design | Day | Brier, ours / with protected | Calibration slope, ours / with protected |
|---|---|---|---|
| OPUS, 5-fold CV | 14 | 0.2055 / 0.2027 | 0.99 / 0.99 |
| OPUS, 5-fold CV | 28 | 0.1845 / 0.1826 | 1.08 / 1.08 |
| OPUS, 5-fold CV | 42 | 0.1748 / 0.1734 | 1.05 / 1.04 |
| OPUS, 5-fold CV | 56 | 0.1609 / 0.1600 | 1.00 / 1.01 |
| Frontiers, 10 × 80/20 | 28 | 0.1850 / 0.1837 | 1.04 / 1.02 |
| Frontiers, 2013 → 2014 | 28 | 0.2023 / 0.1997 | **0.71 / 0.76** |

**Within one pool of terms, the probabilities are well calibrated:** slopes run from 0.99 to 1.08.

**From 2013 to 2014, the slope falls to about 0.7.** The model is over-confident on the next year.
* In this design, calibration uses a random 2013 holdout, so it cannot see the shift.
* The tool itself calibrates on a later term than it trains on.
* Its strict-test slopes on OULAD are 0.95 to 1.20 (§6).

This matches the Phase 4b finding: within-term protocols hide problems that appear on the next term.

## 5. What the frozen tool chose

* **Feature set:** standard in all 70 splits. "Standard + weekly patterns" never cleared the +0.01 PR-AUC margin.
  * So `--pool deployed` behaved exactly like Phase 2's `--pool standard`.
  * The difference from Phase 2 therefore comes from the seeds alone.
* **Model:** an ensemble (E1 or E2) in all 70 splits.

## 6. Fresh seeds vs Phase 2 (ROC-AUC means)

| Study and design | Day | Ours: Phase 2 → Phase 5 | With protected: Phase 2 → Phase 5 |
|---|---|---|---|
| OPUS, 5-fold CV | 14 | 0.7381 → 0.7377 | 0.7457 → 0.7454 |
| OPUS, 5-fold CV | 28 | 0.7863 → 0.7858 | 0.7899 → 0.7907 |
| OPUS, 5-fold CV | 42 | 0.8055 → 0.8048 | 0.8079 → 0.8083 |
| OPUS, 5-fold CV | 56 | 0.8321 → 0.8307 | 0.8336 → 0.8327 |
| Frontiers, 10 × 80/20 | 28 | 0.7887 → 0.7844 | 0.7916 → 0.7880 |
| Frontiers, 2013 → 2014 | 28 | 0.7502 → 0.7506 | 0.7554 → 0.7566 |

**The Phase 2 standing was not luck of the seeds.**
* The largest change is -0.0043, on the Frontiers random split for "ours".
* That cell is still a WIN.

## 7. Retrain with the frozen code (strict term-forward evaluation)

| Dataset | Deployed artifact | Retrained | Predictions identical | Snapshots identical | Test metrics identical |
|---|---|---|---|---|---|
| OULAD | oulad-20261028T060005Z | oulad-20261105T173208Z | yes | yes | yes |
| KU Leuven | kuleuven-20261028T055813Z | kuleuven-20261105T175557Z | yes | yes | yes |
| SED | sed-20261028T061933Z | sed-20261105T175930Z | yes | yes | yes |
| Synthetic | synthetic-20261028T065059Z | synthetic-20261105T192405Z | yes (also term predictions) | yes | yes |

The retrains are in `Model/artifacts/benchmarks/phase5-retrain-20261105T173204Z/`. The deployed models were not touched.

**Criterion 4 is met by construction:** the frozen model must not be worse than the current tool, and it is the current tool.

Strict test metrics of the selected risk model (fail or withdraw) are unchanged from the deployed model cards:

| Week | OULAD (test 2014J): ROC-AUC / PR-AUC / slope | KU Leuven (test 2020-21): ROC-AUC / PR-AUC / slope | SED (held-out courses): ROC-AUC / PR-AUC / slope |
|---|---|---|---|
| 0 | 0.625 / 0.576 / 1.15 | no skill (base rate) | 0.753 / 0.032 / 1.13 |
| 4 | 0.756 / 0.696 / 1.07 | 0.681 / 0.634 / 0.68 | 0.785 / 0.060 / 1.38 |
| 8 | 0.797 / 0.742 / 0.95 | 0.700 / 0.657 / 0.77 | 0.821 / 0.108 / 1.44 |
| 12 | 0.824 / 0.768 / 1.20 | 0.753 / 0.716 / 1.10 | 0.829 / 0.164 / 1.24 |
| 16 | 0.848 / 0.785 / 0.97 | 0.759 / 0.735 / 1.22 | 0.830 / 0.229 / 1.13 |

Failing is rare in SED: 190 of 18,057 test enrolments (1.1%). That is why its PR-AUC values are low even though its ROC-AUC values are high.

## 8. Limits (stated in advance, plus one learned here)

1. **Not an untouched test.** All OULAD rows were used during development. Fresh seeds remove the optimism of reused splits, not of reused data.
2. **The intervals are approximate and wide.**
   * Splits share rows, so the intervals are approximate.
   * Five folds give a t-interval with 4 degrees of freedom.
   * Against OPUS, a WIN would need a gap of roughly 0.01 or more. This design cannot separate differences of 0.001 to 0.004.
3. **The rule ignores the published figures' own uncertainty.** OPUS reports a fold standard deviation of 0.004 to 0.008.
4. **One dataset.** The literature comparison is OULAD only. KU Leuven and SED are external checks with no published comparator in this form.
5. **Learned here:** cross-year calibration from a random holdout is poor (slope about 0.7). Any claim about calibrated probabilities must name the calibration design.

## What this means for the write-up (Phase 6)

1. **Claim:** on OULAD, the tool is ahead of the Frontiers models on both designs, with or without protected attributes.
2. **Claim:** the tool is within the uncertainty of OPUS at days 28 to 56, using no protected attributes. OPUS uses them.
   * At day 14, it is slightly behind and not shown to differ.
   * It is not shown to be better than OPUS anywhere.
3. **Method point:** random-split protocols reward within-term gains that do not carry to the next term (Phase 4b). They also hide cross-year miscalibration (§4). The tool's term-forward evaluation avoids both.

## Code state

* The freeze held: all 33 hashed files are unchanged.
* The deployed models are unchanged.
* The only Phase 5 code change was made before the freeze, to the replica harness: fresh-seed options and saved test predictions.
