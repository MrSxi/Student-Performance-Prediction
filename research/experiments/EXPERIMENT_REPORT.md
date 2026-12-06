# Research-driven improvement of the Student Prediction model: experiment report (28 Oct 2026)

Supporting files in this folder:
* `EXPERIMENT_PLAN.md`: hypotheses and keep or reject rules, written before any experiment ran.
* `BASELINE.md` and `AFTER.md`: every dataset × week × target, before and after.
* `FINAL_COMPARISON.md`: before and after, paired on identical rows.
* `H1.json`, `H2_H3.json`, `H3B.json`, `H4.json`: raw experiment results.

Scripts are in `Model/experiments/`.

**Integrity notes.** Every keep or reject decision used training-term cross-validation or the calibration term (calibration courses for SED). Test results were computed after each decision. The test terms of all datasets were inspected during earlier development, so every test number here is a **development test**. No untouched test period exists in OULAD, KU Leuven or SED. SYNTHETIC results check the pipeline only.

## A. Research findings

**From the literature.** The 40 SLR papers: 31 were read in full from the PDF folder, and 9 only through the draft's summaries.
* Most use small single-institution datasets: 21 of 25 with a known size have under 1,000 records.
* Most judge models on accuracy alone: only 10 of 34 report F1 or AUC.
* Several use mid-course marks (G1/G2, exam points) as inputs.
* None trains on one term and tests on a later one.
* Their accuracies (79-100%) therefore cannot be compared with this tool's numbers.

Direct OULAD comparators, for the same event (Fail or Withdrawn among students still registered):

| Source | How it was read | Use here |
|---|---|---|
| Frontiers in Education 2026 (doi 10.3389/feduc.2026.1917092) | Full text, first 100,000 characters read | Trained on 2013 and tested on 2014 at day 28: ROC-AUC 0.747. Student-grouped random split: 0.7747 |
| OPUS Journal of Society Research 2025 | Abstract and references only. Split details not verified | Random student-disjoint split: day 14 0.747, day 28 0.790, day 56 0.835 |
| IJCISIM (horizon-reliability study) | Search summary only | Random splits overstate later-cohort AUC by about 2.2 points |
| Waheed et al. 2020; Adnan et al. 2021 | Abstract or secondary source | 84-93% accuracy with whole-course data. Not comparable |

**Weaknesses found by error analysis** (calibration-term data unless stated):
1. **C1's tuning grid is pinned at its edges.** For OULAD and KU Leuven, risk and grades always took the smallest setting (7 leaves, 150 trees). SED and OULAD marks took the largest (31 leaves, 500 trees).
2. **E1 is underconfident.** Its calibration slope on the calibration term is 1.06-1.23 on every dataset.
3. **SED grade kappa is lost in the argmax step.** On calibration courses the most likely grade gives kappa 0.09-0.24, against 0.21-0.27 for the expected grade. Argmax favours the modal grade.
4. **Term shift sets a ceiling on OULAD.** Risk ROC-AUC drops by about 0.03 from the calibration term to the test term, and the event rate itself shifts (week 8: 46% → 38%).
5. **SED risk overfits.** C1's training-course ROC-AUC is 0.95-0.99, against 0.74-0.83 on new courses, for a 1% event.

## B. Before and after

### B1. Strict evaluation (term-forward; whole courses held out for SED): development test, paired on identical rows

Only cells that changed are listed. Every other dataset × week × target cell is identical; see `FINAL_COMPARISON.md`.

| Dataset | Week | Target | Before → after | Primary metric | Change [95% CI] | Trade-offs |
|---|---|---|---|---|---|---|
| OULAD | 4 | risk | C1 → E2 | PR-AUC 0.678 → 0.696 | **+0.018 [+0.015, +0.021]** | ROC-AUC 0.750 → 0.756; Brier 0.1962 → 0.1925; log loss 0.578 → 0.568 |
| OULAD | 16 | risk | C1 → E2 | PR-AUC 0.766 → 0.785 | **+0.019 [+0.017, +0.022]** | ROC-AUC 0.847 → 0.848; Brier 0.1441 → 0.1428; log loss 0.446 → 0.441 |
| KU Leuven | 8 | risk | E1 → E2 | PR-AUC 0.659 → 0.657 | -0.002 [-0.012, +0.010] | neutral |
| KU Leuven | 16 | risk | E1 → E2 | PR-AUC 0.734 → 0.735 | +0.002 [-0.009, +0.013] | ROC-AUC 0.753 → 0.759; Brier +0.001 |
| SED | 0 | grade | C1 → C1 (expected grade) | QWK 0.084 → 0.252 | **+0.168 [+0.158, +0.178]** | exact 0.323 → 0.235; within one 0.615 → 0.584 |
| SED | 4 | grade | B1 → B1 (expected) | QWK 0.080 → 0.270 | **+0.190 [+0.182, +0.197]** | exact 0.312 → 0.244; within one 0.584 → 0.611 |
| SED | 8 | grade | B1 → B1 (expected) | QWK 0.093 → 0.266 | **+0.173 [+0.166, +0.181]** | exact 0.314 → 0.246; within one 0.587 → 0.614 |
| SED | 12 | grade | B1 → B1 (expected) | QWK 0.104 → 0.269 | **+0.165 [+0.158, +0.173]** | exact 0.312 → 0.240; within one 0.585 → 0.614 |
| SED | 16 | grade | C1 → C1 (expected) | QWK 0.247 → 0.295 | **+0.048 [+0.035, +0.061]** | exact 0.309 → 0.187; within one 0.612 → 0.568 |

Grade probabilities and multiclass log loss are unchanged by the grade rule. Marks, GPA and every OULAD and KU Leuven grade cell are unchanged. SYNTHETIC (pipeline check only) moved to the median-grade rule: QWK +0.006 to +0.025 at weeks 4-16, -0.019 at week 0.

### B2. Literature-style comparison (OULAD; random student split or trained on 2013 and tested on 2014; scores visible on submission)

These numbers are **not comparable with B1**, because the split and the timing of scores differ. "Ours" is the model the tool's own rule picks on the benchmark's calibration part, so no test rows were used to choose it. Earlier summaries quoted the best model on the test rows, which is slightly optimistic. Artifact: `artifacts/benchmarks/oulad-literature-20261028T055234Z`.

| Day (ours) | Protocol | Published ROC-AUC | Ours (rule-selected) [95% CI] | Verdict |
|---|---|---|---|---|
| 14 (13) | random | OPUS 0.747 | E1 0.734 [0.721, 0.747] | slightly behind (the interval just reaches it; one day less data) |
| 28 (27) | random | OPUS 0.790; Frontiers 0.775 | E1 0.785 [0.772, 0.796] | tie with OPUS; point estimate above Frontiers, but the intervals overlap |
| 28 (27) | trained on 2013, tested on 2014 | Frontiers 0.747 | E1 0.750 [0.743, 0.758] | tie. The earlier "ahead" (RF 0.758) was the best model on the test rows |
| 56 (55) | random | OPUS 0.835 | E1 0.822 [0.810, 0.833] | behind by about 0.013 |

Other day-27 results under the random split: PR-AUC 0.758 (OPUS 0.770, Frontiers average precision 0.746); accuracy 0.727 and F1 0.647 (OPUS 0.724 and 0.656).

## C. Experiments and implementation changes

| ID | Hypothesis | Decision (calibration term) | Development-test check | Kept? |
|---|---|---|---|---|
| H1 | A wider C1 grid (10 settings, a superset of the 3) | C1 improved in 40% of cells (60% needed); mean +0.07%; 2 KU Leuven grade cells worse than the margin | marks worse (OULAD week 8 MAE +0.37 [+0.29, +0.44]; SED weeks 4, 12 and 16 +0.08 to +0.19, all intervals above 0); risk ±0.003 | **No** |
| H2 | Platt recalibration of E1 | cross-fitted log loss better in 60% of cells (75% needed); changes ±0.001 | not used | **No** |
| H3 | One grade-summary rule for all datasets | argmax has the best mean QWK (0.267 vs median 0.265, expected 0.243) | none | **No** |
| H3b | One grade-summary rule per dataset (added after H3 failed; labelled post hoc) | SED: expected (QWK 0.145 → 0.231); OULAD and KU Leuven: argmax | SED QWK +0.05 to +0.19, intervals above 0; exact -7 to -12 points | **Yes** |
| H4 | E2 = calibrated B1 + C1 + random forest, using the incumbent-plus-margin rule | selected at OULAD weeks 4 and 16 | +0.018 and +0.019 PR-AUC, intervals above 0 | **Yes** |

Notes on the production retrain:
* With E2 available, the existing feature-set rule (§4.11 of the implementation notes) chose standard features plus E2 at KU Leuven weeks 8 and 16, instead of weekly patterns plus E1. Both choices were made on calibration data. The test effect is neutral (±0.002).
* The first final retrain was not bit-for-bit reproducible: E2's calibration scores differed by about 1e-5. The cause was the forest predicting in parallel threads. Forest prediction now uses one thread. All four datasets were retrained, and KU Leuven then reproduced bit-for-bit.

**Files changed:**
* `src/studentpred/models/heads.py`: random-forest member, E2, `is_calibrated`, deterministic forest prediction.
* `src/studentpred/training.py`: E2 in the selection rule; `_eval_ordinal` and `choose_grade_rule` (H3b); grade rule stored in the manifest; loop-variable fixes.
* `src/studentpred/metrics.py`: `summarise_grades`; a rule argument in `ordinal_metrics`.
* `src/studentpred/service.py`, `batch.py`, `dashboard.py`, `selection_metrics.py`: predicted grade and grade rule served and shown.
* `src/studentpred/benchmark.py`: E2 and the rule-selected model.
* `src/studentpred/modelcard.py`: E2 and grade-rule text.
* UI (`ui/js/app.js`, `ui/js/charts.js`): E2 in Model quality; "Predicted grade" on One student and Score a file.
* Docs (`README.md`, `docs/DATA_AND_FEATURES.md`, `docs/model_cards/*`) and the implementation notes.

**Tests:** 102 at the start of this work, 108 now. New tests cover grade summary rules, the per-dataset rule choice, the grade rule recorded and served, E2 selection, E2 as the mean of three calibrated members, and bit-for-bit reproducibility with the forest. Ruff on `src` and `tests`: 11 findings → 0. Mypy: 4 errors → 0.

**Commands actually run:**
* `pytest`, `ruff check src tests`, `mypy src`.
* Baseline reproduction (KU Leuven and OULAD, identical).
* `experiments/baseline_report.py`, `h2_h3.py`, `h3b_per_dataset.py`, `h1_wide_grid.py` (4 datasets), `compare_h1.py`, `h4_rf_ensemble.py`.
* `studentpred train` (4 datasets, twice).
* `studentpred benchmark --dataset oulad`, `experiments/final_comparison.py`.
* Final reproducibility check (KU Leuven, bit-for-bit).
* API check: the dashboard's evaluation equals the stored files, with missing values normalised.

**Rollback:** code backup in `Model/_rollback/20261028T020625`. The previous models are kept in `artifacts/`, and `LATEST_POINTERS.txt` names them.

## D. Scientific assessment

* **Against the previous version, the model is better in two specific places.**
  * OULAD risk at weeks 4 and 16: PR-AUC +0.018 to +0.019, ROC-AUC +0.001 to +0.006, with Brier and log loss also better. These are small effects with intervals clearly above zero.
  * SED letter grades: kappa roughly triples at weeks 0-12 (0.08-0.10 → 0.25-0.27). That is large and clearly significant. The real cost is fewer exact hits (-7 to -12 points), and at weeks 0 and 16 also fewer within-one hits.
  * Everything else is unchanged or neutral.
  * SED grade agreement is still only "fair" (kappa about 0.27). The data contain LMS activity only, no marks during the term.
* **Against published work under comparable conditions, the model ties; it does not lead.**
  * Tied at day 28 (random split and 2013 → 2014).
  * Slightly behind at day 14.
  * Behind by about 0.013 ROC-AUC at day 56 against OPUS, whose methods could not be verified.
  * The weekly features, the wider grid and the extra ensemble did not close the day-56 gap. The evidence points to protocol differences and a ceiling from term shift, not to a missing algorithm.
  * The model's advantage over the 40 SLR papers lies in methodology, not proven accuracy: strict time-aware testing, calibration, uncertainty, fairness audit, external datasets and a working tool.
* **Selection effects.** Six hypotheses were tested and two kept. H3b was added after H3 failed, so it carries a mild risk of multiple testing. Its effect on SED (+0.17 kappa, interval about ±0.01) is far larger than plausible selection noise.

## E. Documentation updated

* This report.
* `EXPERIMENT_PLAN.md`, `BASELINE.md`, `AFTER.md` and `FINAL_COMPARISON.md`.
* The implementation notes, section 4.12.
* `README.md` and `docs/DATA_AND_FEATURES.md` (selection rules).
* Regenerated model cards in `Model/docs/model_cards/`.

## F. Remaining opportunities, ranked

| Rank | Opportunity | Expected value | Evidence | Cost | Overfitting risk |
|---|---|---|---|---|---|
| 1 | A truly untouched test: freeze this method and score one never-inspected split once, for example new OULAD-like data or a held-back KU Leuven year if one is released | High for any claim against the literature | Needed for a confirmatory claim | Low (method frozen) | None |
| 2 | Term-shift adaptation: recalibrate on the most recent term, or weight recent terms more | Medium. Targets the 0.03 drop from calibration to test | Base-rate shift seen (46% → 38%) | Medium | Medium |
| 3 | SED rare-event risk: stronger regularisation or simpler models for 1% events | Medium for SED risk | Training AUC 0.95-0.99 vs 0.74-0.83 on new courses | Medium | Medium |
| 4 | Grade rule per week rather than per dataset | Small | Not tested | Low | High (more choices) |
| 5 | Wider tuning or more algorithms | Low | H1 and H2 rejected; RF alone is weaker than C1 on SED | High | High |

## Observation ledger (mle-workflow)

| Iteration | Change | Metric movement | Decision | Lesson |
|---|---|---|---|---|
| H1 | Wider grid | ±0 on the calibration term; worse marks on test | rejected | Cross-validation within the training terms picks larger models that do not carry over to a later term. The grid is not the bottleneck |
| H2 | Recalibrate E1 | ±0.001 log loss | rejected | A slope of 1.1-1.2 had almost no cost here |
| H3 / H3b | Grade summary rule | +0.17 QWK on SED; none on OULAD or KU Leuven | kept per dataset | The best point summary depends on how skewed the grade distribution is |
| H4 | E2 with a forest | +0.02 PR-AUC at OULAD weeks 4 and 16 | kept | Diverse ensembles help where the members disagree; the incumbent-plus-margin rule blocks them elsewhere |
| Reproducibility | One-thread forest prediction | E2 scores exactly reproducible | kept | Parallel prediction adds trees in a varying order, so threads change rounding |
