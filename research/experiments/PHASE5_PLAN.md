# Phase 5 plan: freeze and confirm (written 5 Nov 2026, before any Phase 5 run)

## 1. What is frozen
**The deployed tool method.** Phases 4 and 4b adopted nothing, so this is the method that produced the 28 Oct 2026 models:
* the risk model ladder B0, B1, C1, RF, E1 and E2, with margin selection on calibration data;
* the feature-set choice between standard and + weekly patterns, under the same margin;
* tuning "light", monotone constraints on, and seed 42.

Freeze record: `PHASE5_FREEZE.json`.
* It holds the SHA-256 of every pipeline file (33 files: all of `src/studentpred`, `config/settings.json` and the two Phase 5 scripts).
* Combined hash: `4683eca4f24aef2cde72e31b6bad05f79265c67589d5d7032bc596ddff3ee130`.
* Package versions: numpy 2.4.1, pandas 2.3.3, scikit-learn 1.8.0, lightgbm 4.7.0, scipy 1.17.0, pyarrow 23.0.0, Python 3.14.

The replica runs with `--pool deployed`, which is the tool's own feature-set choice. Phase 2 used `--pool standard` (standard features only). This change was made deliberately, in advance, so that the confirmation tests exactly what the tool does.

Nothing in the frozen files changes between this plan and the results. The only code change made for Phase 5 was to the replica harness, before freezing: fresh-seed options and saved test predictions. A unit test checks that the default seeds still reproduce the Phase 2 splits.

## 2. Fresh seeds (never used in any earlier phase)
Earlier seeds:
* Phase 2: 5-fold seed 42; repeated splits 0-9 (calibration 1000-1009); 2013 → 2014 calibration seeds 0-4.
* Phase 3: the Phase 2 folds.
* Phase 4: fold seed 7. Phase 4b: fold seed 11.

Phase 5 seeds:
* **5-fold design (OPUS):** fold seed 2026 (calibration holdouts 2026-2030).
* **Repeated 80/20 splits (Frontiers):** seeds 2026-2035 (calibration 3026-3035), 10 splits as in the design.
* **2013 → 2014 (Frontiers):** calibration seeds 2026-2030.

## 3. What is run (once)
1. **Literature replica, both feature policies.**
   * OPUS 5-fold CV at days 14, 28, 42 and 56.
   * Frontiers repeated split at day 28 (cut-off 27).
   * Frontiers 2013 → 2014 at day 28.
   * The LEAP preprint is not a valid target and is not run.

   Command: `python -m studentpred replicate --only opus_cv frontiers_pool frontiers_temporal --pool deployed --fold-seed 2026 --seed-offset 2026`
2. **Verdicts:** `python experiments/phase5_confirm.py <run dir> PHASE5_CONFIRM.json`.
3. **Strict term-forward and external checks.**
   * Retrain OULAD, KU Leuven, SED and synthetic with the frozen code: `experiments/phase5_retrain.py`. Its output goes to `artifacts/benchmarks/`, so the deployed models are not touched.
   * Compare the predictions and test metrics with the deployed models. Expected: identical, since retraining is bit-for-bit reproducible. Any difference will be reported, not fixed.

## 4. Verdict rules (from `PLAN_BEAT_LITERATURE.md` §1, fixed before this run)
* **WIN:** the mean ROC-AUC is above the published value **and** the lower 95% bound of that mean is above it.
* **LOSS:** the upper bound is below the published value.
* **TIE:** anything else.

The 95% bound is computed as follows:
* **5-fold and repeated designs:** a t-interval of the mean over the splits. It is approximate, because splits share rows.
* **2013 → 2014 design:** one fixed test year, so a student-cluster bootstrap of the 5-seed mean (2000 resamples, seed 0) is used.

Further rules:
* **Primary comparison:** like-for-like policy. "ours" (no protected attributes) is compared with the published figure without demographics, and "with_protected" with the figure that includes demographics.
* **Secondary comparison:** "ours" against the with-demographics figure. This supports the claim "equal accuracy without protected attributes".
* **PR-AUC:** compared with the same rule where OPUS reports it (days 14, 28, 42 and 56 with demographics, and day 28 without). Frontiers reports none.
* **Calibration:** Brier score and calibration slope are reported. No study reports calibration.
* **Criterion 4 (strict term-forward):** the frozen model must not be worse than the current tool. It is the current tool, so this is checked by the retrain comparison in §3.3.

## 5. Limits stated in advance
* Every OULAD row has been seen during development. New seeds reduce the optimism of reused splits, but this is **not an untouched test**.
* The test terms of the strict evaluation are development tests.
* The results are reported as they come out, with no changes after seeing them.
