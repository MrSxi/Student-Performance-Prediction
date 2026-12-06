# Experiment plan: research-driven improvement (written 28 Oct 2026, before any experiment was run)

## Iteration compact (mle-workflow)

| Item | Content |
|---|---|
| Goal | A measurably better model on real data (OULAD, KU Leuven, SED) without weakening leakage safeguards, calibration or the dashboard |
| Who cares | Advisors (who act on the High list and on the risk, grade and mark shown), and the research write-up (claims against published work) |
| Decision changed | Which students are flagged, what risk, grade and mark is shown, and what can be claimed against the literature |
| Success metric | Calibration-term primary metric of the affected head: risk PR-AUC, grade QWK, mark MAE |
| Guardrails | Calibration (slope, Brier, log loss), exact-grade accuracy, interval coverage, training time at most 3x, all tests pass |
| Unacceptable mistakes | Any leakage, any decision made from the test term, a gain in one metric that silently damages calibration or another output |
| Baseline | `outputs/experiments/BASELINE.md` (artifacts oulad-20261027T204433Z, kuleuven-20261027T210905Z, sed-20261027T211607Z, synthetic-20261027T211049Z) |
| Rollback | Code backup in `Model/_rollback/20261028T020625`. Previous artifacts are kept in `artifacts/`, with `LATEST_POINTERS.txt` naming them |

## Rules that apply to every experiment

* **Every decision uses training-term cross-validation or the calibration term (calibration courses for SED) only.** Test-term results are computed only after the decision is recorded, and they never change it.
* The test terms were inspected during earlier development, so all test numbers are labelled **development test**. No untouched test period exists in these datasets. Every term or course of each dataset has been looked at.
* Splits, eligible rows, checkpoint cut-offs, targets and feature sets are identical for baseline and candidate. Candidates use the feature set each head currently uses (from the baseline manifest), so only the factor under test changes.
* "Margin" means the existing selection margin: +0.01 PR-AUC or QWK, or a 1% lower MAE.
* SYNTHETIC data is run only to check the code; it is never used as evidence.

## Hypotheses, in priority order

### H1. A wider C1 search space

* **Limitation:** C1 tries 3 settings. In OULAD, KU Leuven and SYNTHETIC, tuning picked the smallest setting (7 leaves, 150 trees) for every risk and grade head. In SED, and for OULAD marks, it mostly picked the largest (31 leaves, 500 trees). The optimum is likely outside the grid.
* **Change:** the same grouped 3-fold cross-validation on the training terms, over a wider grid. Leaves from 3 to 63, trees from 100 to 800, learning rate 0.03 to 0.1, minimum leaf size 20 to 160.
* **Primary metric:** C1 calibration-term primary metric. **Keep if** all of these hold on the 3 real datasets:
  * C1 improves on average across all (dataset, week, head) cells;
  * it improves in at least 60% of the cells;
  * no cell gets worse by more than the margin;
  * training time is at most 3x.

### H2. Recalibrate the E1 average

* **Limitation:** on the calibration term, E1's calibration slope is 1.06-1.23 on every dataset, so it is underconfident. B1 and C1 are 1.00 by construction.
* **Change:** a Platt (logistic) recalibration of the logit of E1, fitted on the calibration term. It is monotone, so ranking (ROC-AUC, PR-AUC) cannot change.
* **Primary metric:** log loss. To avoid judging a calibrator on the rows it was fitted to, the decision uses 5-fold cross-fitting grouped by student on the calibration term. **Keep if** cross-fitted log loss improves in at least 75% of risk cells and mean Brier does not get worse.

### H3. How the predicted grade is summarised

* **Limitation:** the reported grade is the most likely grade (argmax). On SED calibration courses that gives QWK 0.09-0.24, while the probability-weighted expected grade gives 0.21-0.27. Argmax favours the commonest grade. QWK rewards being close.
* **Change:** a single summary rule (argmax, median grade, or rounded expected grade), chosen on the calibration term for the B1 and C1 grade models. It is used for QWK, exact accuracy and model selection. The grade probabilities themselves, and so log loss, do not change.
* **Primary metric:** calibration-term QWK. **Keep** the rule with the highest mean calibration QWK over the real datasets if it beats argmax by at least the margin. **Trade-off to report:** exact-grade accuracy, which argmax maximises by definition.
* **Rejected before testing:** deriving the grade from the predicted mark. On SED calibration courses it gave QWK 0.07-0.08, worse than either summary of the grade model.

### H4. A random forest in the ensemble (only if H1-H3 leave time)

* **Limitation:** in the literature benchmark, the random forest often had the best PR-AUC (for example 0.729 vs C1 0.695 at week 4 when trained on 2013 and tested on 2014).
* **Change:** E2 averages the calibrated B1, C1 and RF, held to the same incumbent-plus-margin rule as E1.
* **Keep if** E2 is selected by the existing rule in at least one real-data cell, and does not reduce the calibration-term primary metric anywhere it is selected.

## Reporting

Every experiment is reported with its calibration-term decision. After the decision, its development-test change is reported with paired student-cluster bootstrap intervals on the same rows. Rejected experiments are reported as well.
