# Early warning on OULAD: a pre-registered comparison with published results under matched protocols

Phase 6 write-up (5 Nov 2026). This file is the record. The LaTeX version for Overleaf is `research/OULAD_Comparison_Amir_Besher.tex` (XeLaTeX).

**Every result here is a development test.** All OULAD rows were seen while the method was built. The final confirmation used fresh split seeds, not fresh data.

## Abstract

**What was compared.** The risk model of a checkpoint early-warning tool was compared with the two strongest peer-reviewed results on OULAD, the Open University Learning Analytics Dataset (Oğul and Balcıoğlu 2026, Wu, Jia and Pham 2026).

**How.**
* The event is a final result of Fail or Withdrawn.
* Each study's population, cut-off day and evaluation design were reproduced. Every published row count was matched exactly.
* The verdict rule was fixed in advance, and the pipeline was frozen by SHA-256 hash.
* The frozen pipeline was scored once on split seeds never used during development.

**Results.**
* **Wu et al. (Frontiers):** the tool is ahead on their random student split even without protected attributes, 0.784 ROC-AUC against their 0.775 with all features. On their 2013 → 2014 split it ties without protected attributes and is ahead with them.
* **Oğul and Balcıoğlu (OPUS):** every comparison ties, on ROC-AUC and PR-AUC at days 14, 28, 42 and 56. Our means are 0.001 to 0.004 below theirs.
* **Protected attributes** add 0.002 to 0.008 ROC-AUC to our model. Removing demographic or background variables cost the published models 0.012 to 0.026.

**Two findings change how such benchmarks should be read.**
1. Assessment-detail features gain 0.004 to 0.006 in random splits, yet lost 0.010 at week 4 on the next term.
2. Calibration slope falls to about 0.7 from 2013 to 2014 when calibration uses a random holdout.

## 1. Question

Does the tool's risk model, unchanged and with no protected attributes, match or beat the best published OULAD early-warning results when it is evaluated exactly as those studies were?

The pre-registered definition of "beat" (`PLAN_BEAT_LITERATURE.md` §1) has four parts:
1. Same event, population, cut-off and kind of split.
2. A mean ROC-AUC above the published value, with the lower 95% bound also above it.
3. PR-AUC and calibration reported.
4. No loss on the tool's own strict term-forward test.

## 2. Data, event and comparators

**Data and event.**
* OULAD (Kuzilek, Hlosta and Zdrahal 2017): 32,593 module enrolments in 2013 and 2014.
* Event: final result Fail or Withdrawn, against Pass or Distinction.

**Comparators.** Both were read in full (`TARGETS.md`).

| Study | Design | Cut-off | Published ROC-AUC |
|---|---|---|---|
| Oğul and Balcıoğlu (2026), OPUS Journal of Society Research | StratifiedGroupKFold by student, 5 folds, gradient boosting with demographics | records up to day 14, 28, 42, 56 | CV means 0.747 / 0.792 / 0.812 / 0.835. Day-28 held-out test 0.790, or 0.778 with demographics excluded |
| Wu, Jia and Pham (2026), Frontiers in Education | GroupShuffleSplit by student 80/20, seed 42 | before day 28 | All 22 features (incl. protected): 0.7747 (HistGB). Behaviour only: 0.7504 |
| Wu, Jia and Pham (2026), year split | train 2013, test 2014 | before day 28 | All features: 0.7470 (random forest). Behaviour only: 0.7090 (HistGB) |

**Not used as targets.**
* Lê, Abel and Laforge (2026, arXiv:2605.25794) reports 0.806 and 0.860. It is not used, for three reasons:
  * it splits by row, not by student;
  * it keeps students who had already withdrawn;
  * it is not peer-reviewed.
* Zhu et al. (2026, iJET) is available as an abstract only.

## 3. Method

### 3.1 The model (the tool's own, unchanged)

**Candidate models.** For each checkpoint the tool fits a ladder of candidates:
* **B0:** the base rate.
* **B1:** class-weighted logistic regression.
* **C1:** LightGBM, with monotone constraints and light tuning.
* **E1:** the average of the calibrated B1 and C1 probabilities.
* **E2:** the average of calibrated B1, C1 and a random forest.

**Probability calibration.** Probabilities are recalibrated (Platt or isotonic) on a calibration part that is grouped by student.

**Selection.** A more complex model replaces a simpler one only if it beats it by +0.01 PR-AUC on the calibration part. The same margin decides whether richer weekly features replace the standard set.

**Inputs.** Prior education, previous attempts, credits, registration day, activity totals and coursework already due. No protected attributes.

### 3.2 Matched protocols (the replica, `studentpred/replica.py`)

* **Population.** All 32,593 enrolments are kept, with each study's exclusion rule applied exactly. The row counts match the papers:
  * OPUS: 28,061 / 27,522 / 27,012 / 26,513 at days 14 / 28 / 42 / 56;
  * Frontiers: 27,553.
* **Cut-off.** Daily click data reproduce "up to day d" (OPUS) and "before day 28" (Frontiers).
* **Score timing.** As in both studies, a coursework score counts from the day it was submitted.
* **Designs.**
  * OPUS: 5-fold student-grouped CV.
  * Frontiers: 10 repeated student-grouped 80/20 splits, and 2013 → 2014 with 5 calibration seeds.
  * Every training part keeps a 20% student-grouped calibration part for the tool's calibrators and selection rule.
* **Feature policies.**
  * "Ours" is the tool's inputs.
  * "With protected" adds gender, region, deprivation band, age band and disability. This policy exists only so the comparison with figures that use these attributes is like for like. The tool never uses them.

### 3.3 Verdict rule (fixed before the confirmation run)

* **WIN:** the mean is above the published value **and** so is the lower 95% bound.
* **LOSS:** the upper bound is below the published value.
* **TIE:** anything else.

How the bounds were computed:
* **Cross-validation and repeated splits:** a t-interval of the mean over splits. It is approximate, because splits share rows.
* **2013 → 2014:** one fixed test year, so a student-cluster bootstrap of the 5-seed mean was used (2,000 resamples).

### 3.4 Freeze and fresh seeds

* **Freeze.** 33 pipeline files were hashed (combined SHA-256 `4683eca4…ee130`), with the package versions recorded. All hashes still matched after the runs.
* **Fresh seeds.** The confirmation used fold seed 2026, repeated-split seeds 2026-2035 and calibration seeds 2026-2030. No earlier phase had used them.
* **One run.** The pipeline was scored once, with no changes after seeing the results.

## 4. Results under the published protocols (Phase 5, fresh seeds)

**Table 1. ROC-AUC, like-for-like policy**

| Study and design | Day | Policy | Published | Ours, mean [95% CI] | Verdict |
|---|---|---|---|---|---|
| OPUS, 5-fold CV | 14 | with protected | 0.747 | 0.7454 [0.7390, 0.7519] | TIE |
| OPUS, 5-fold CV | 28 | with protected | 0.792 | 0.7907 [0.7820, 0.7994] | TIE |
| OPUS, 5-fold CV | 28 | ours vs "demographics excluded" test | 0.778 | 0.7858 [0.7762, 0.7954] | TIE |
| OPUS, 5-fold CV | 42 | with protected | 0.812 | 0.8083 [0.7961, 0.8206] | TIE |
| OPUS, 5-fold CV | 56 | with protected | 0.835 | 0.8327 [0.8282, 0.8371] | TIE |
| Frontiers, 10 × 80/20 | 28 | with protected | 0.7747 | 0.7880 [0.7835, 0.7924] | **WIN** |
| Frontiers, 10 × 80/20 | 28 | ours vs behaviour only* | 0.7504 | 0.7844 [0.7805, 0.7884] | **WIN** |
| Frontiers, 2013 → 2014 | 28 | with protected | 0.7470 | 0.7566 [0.7490, 0.7643] | **WIN** |
| Frontiers, 2013 → 2014 | 28 | ours vs behaviour only* | 0.7090 | 0.7506 [0.7430, 0.7584] | **WIN** |

\* Frontiers' behaviour-only models drop all nine background variables, including prior education, previous attempts and credits, which "ours" keeps. These two wins therefore partly reflect information their model did not have. Table 2 is the stricter test.

**Table 2. No protected attributes, against figures that use them**

| Study and design | Day | Published, with protected attributes | Ours, no protected attributes | Verdict |
|---|---|---|---|---|
| OPUS, 5-fold CV | 14 | 0.747 | 0.7377 [0.7283, 0.7471] | TIE, on the edge |
| OPUS, 5-fold CV | 28 | 0.792 | 0.7858 [0.7762, 0.7954] | TIE |
| OPUS, 5-fold CV | 42 | 0.812 | 0.8048 [0.7904, 0.8193] | TIE |
| OPUS, 5-fold CV | 56 | 0.835 | 0.8307 [0.8258, 0.8355] | TIE |
| Frontiers, 10 × 80/20 | 28 | 0.7747 | 0.7844 [0.7805, 0.7884] | **WIN** |
| Frontiers, 2013 → 2014 | 28 | 0.7470 | 0.7506 [0.7430, 0.7584] | TIE |

At OPUS day 14, the upper bound clears the target by only 0.0001, and the mean is 0.009 below it. It is reported here as slightly behind, not as a match.

**Table 3. PR-AUC (OPUS reports it, Frontiers does not) and calibration (neither reports it)**

| Study and design | Day | PR-AUC, with protected [95% CI] | OPUS PR-AUC | Verdict | Brier, ours / with | Calibration slope, ours / with |
|---|---|---|---|---|---|---|
| OPUS, 5-fold CV | 14 | 0.7089 [0.6995, 0.7183] | 0.713 | TIE | 0.205 / 0.203 | 0.99 / 0.99 |
| OPUS, 5-fold CV | 28 | 0.7687 [0.7586, 0.7787] | 0.772 | TIE | 0.185 / 0.183 | 1.08 / 1.08 |
| OPUS, 5-fold CV | 42 | 0.7845 [0.7726, 0.7963] | 0.791 | TIE | 0.175 / 0.173 | 1.05 / 1.04 |
| OPUS, 5-fold CV | 56 | 0.8108 [0.8003, 0.8214] | 0.816 | TIE | 0.161 / 0.160 | 1.00 / 1.01 |
| Frontiers, 10 × 80/20 | 28 | | | | 0.185 / 0.184 | 1.04 / 1.02 |
| Frontiers, 2013 → 2014 | 28 | | | | 0.202 / 0.200 | **0.71 / 0.76** |

**PR-AUC, ours at day 28:** 0.7638 [0.7537, 0.7739] against OPUS's 0.760 with demographics excluded. **TIE.**

**What the frozen tool chose:**
* the standard features in all 70 splits;
* an ensemble (E1 or E2) in all 70 splits.

**Against the earlier run (Phase 2, seed 42):** every mean moved by less than 0.005.

## 5. Strict term-forward evaluation (the tool's own test, kept separate)

This is how the tool is used:
* train on earlier terms;
* calibrate and select on a later term;
* test on a term that comes after both.

Retraining with the frozen code reproduced the deployed models bit for bit on all four datasets: predictions, snapshots and test metrics. The checkpoint at week k uses data up to day 7k - 1.

**Table 4. Selected risk model on the held-out test, ROC-AUC [95% student-cluster bootstrap] / PR-AUC / calibration slope**

| Week | OULAD: test 2014J, event rate 34-47% | KU Leuven: test 2020-21, 1,399 enrolments, event rate 45.5% | SED: 443 held-out courses, 18,057 enrolments, event rate 1.1% |
|---|---|---|---|
| 0 | 0.625 [0.615, 0.635] / 0.576 / 1.15 | no skill shown (base rate kept) | 0.753 [0.722, 0.784] / 0.032 / 1.13 |
| 4 | 0.756 [0.746, 0.767] / 0.696 / 1.07 | 0.681 [0.651, 0.711] / 0.634 / 0.68 | 0.785 [0.749, 0.820] / 0.060 / 1.38 |
| 8 | 0.797 [0.787, 0.806] / 0.742 / 0.95 | 0.700 [0.669, 0.724] / 0.657 / 0.77 | 0.821 [0.791, 0.848] / 0.108 / 1.44 |
| 12 | 0.824 [0.814, 0.834] / 0.768 / 1.20 | 0.753 [0.724, 0.778] / 0.716 / 1.10 | 0.829 [0.797, 0.858] / 0.164 / 1.24 |
| 16 | 0.848 [0.838, 0.857] / 0.785 / 0.97 | 0.759 [0.734, 0.784] / 0.735 / 1.22 | 0.830 [0.797, 0.860] / 0.229 / 1.13 |

How each dataset is split and what counts as the event:
* **OULAD:** trains on 2013B and 2013J and calibrates on 2014B. Event: Fail, or Withdrawn after the cut-off.
* **KU Leuven** (Tiukhova et al. 2026): trains on 2018-19 and calibrates on 2019-20. Event: not passing at the first exam attempt.
* **SED** (Kassim et al. 2025): one semester, so whole courses are held out (60/20/20). Event: grade F. Its low PR-AUC values reflect the 1.1% event rate.

These numbers are not comparable with Tables 1-3. They use a later term or unseen courses, not a random split of pooled terms.

## 6. What each change and information source contributed

**Table 5. ROC-AUC change, days 14 / 28 / 56 (OPUS population, policy "ours" unless stated)**

| Change or information source | Evidence | Day 14 | Day 28 | Day 56 | Outcome |
|---|---|---|---|---|---|
| Matching each study's population, cut-off day and design | earlier approximate benchmark vs Phase 2 replica | +0.004 | +0.001 | +0.010 | measurement only. It closed the apparent day-56 gap |
| Protected attributes, our model | Phase 5, with minus ours | +0.008 | +0.005 | +0.002 | benchmark only |
| Richer weekly features | Phase 3, development rows | +0.0004 | +0.0026 | +0.0026 | tool candidate, not chosen |
| Day-level click detail | Phase 3 | +0.0004 | +0.0012 | +0.0008 | dropped |
| Assessment detail (all submissions by the cut-off, per-kind scores) | Phase 3 | +0.0029 | +0.0042 | +0.0045 | tested, not adopted |
| All three combined | Phase 3 | +0.0035 | +0.0074 | +0.0066 | not adopted |
| One model per module instead of one pooled model | Phase 3 | -0.020 | -0.018 | -0.017 | dropped |
| Assessment detail offered to the tool's margin rule | Phase 4, fresh folds (seed 7) | 0.000 | 0.000 | 0.000 | never chosen, not adopted |
| Paired-evidence feature rule | Phase 4b, fresh folds (seed 11) | +0.0006 | +0.0079 | +0.0046 | failed the term-forward guard, not adopted |

**Under a term shift, the same additions did not help:**
* **Assessment detail, 2013B → 2013J (E1):** -0.005.
* **All new features combined:** -0.007.
* **Paired-evidence rule (train 2013B, choose on 2013J, score 2014B):**
  * -0.010 at week 4, where it chose assessment detail;
  * 0 at weeks 8 and 12;
  * +0.006 at week 16.

**Protected attributes in the published models:**
* OPUS lost 0.012 at day 28 without demographics.
* Frontiers' HistGB lost 0.024 on the random split and 0.026 on the year split without background variables.

**Protocol inflation.** On the preprint's own protocol (row-level split, already-withdrawn students kept), our model scores 0.845 and 0.887 at days 28 and 56. Under OPUS's protocol it scores 0.786 and 0.832. That protocol adds about 0.06 ROC-AUC.

## 7. Discussion

1. **Most of the earlier gap was measurement.**
   * Before the replica, the tool looked 0.013 behind OPUS at days 14 and 56.
   * Matching the population, the cut-off day and the evaluation design closed most of that gap, and day 56 became a tie.
   * Benchmark comparisons on OULAD need the exclusion rule and the split design stated exactly. A row-level split alone adds about 0.06.
2. **Equal accuracy without protected attributes.**
   * Without gender, region, deprivation, age or disability, the tool is ahead of the Frontiers random-split figure that uses them.
   * It is within the uncertainty of OPUS at days 28 to 56.
   * Protected attributes add little to this model (0.002 to 0.008), because prior study and early behaviour already carry most of that signal.
   * The exception is day 14, when little behaviour has been observed and demographics carry more weight. There the tool is slightly behind.
3. **Random splits reward gains that do not carry to the next term.**
   * Assessment detail helped consistently within a pool of terms, in three separate experiments.
   * It hurt under a term shift, and at week 4 of the next term.
   * Within-pool calibration also looked excellent (slope about 1), but fell to about 0.7 across years.
   * A tool that predicts next term's students should be judged term-forward. Its calibrator should be fitted on a later term, as this tool's is.

## 8. Limitations

1. **Development test.** All OULAD rows were used during development. Fresh seeds remove the optimism of reused splits, not of reused data. A new OULAD-like release, scored once, would be the true test.
2. **Comparator figures differ in kind.**
   * **OPUS:** the day 14, 42 and 56 figures are CV means on the authors' development data, with a fold standard deviation of 0.004 to 0.008. The rule ignores that spread, and the paper does not list exactly which variables "demographics excluded" removes.
   * **Frontiers:** each figure comes from a single split, so its split-to-split spread is unknown.
3. **The intervals are approximate and wide.**
   * Splits share rows, so the intervals are approximate.
   * Five folds give 4 degrees of freedom.
   * The design cannot separate differences of 0.001 to 0.004. Against OPUS, a win would have needed a gap of about 0.01.
4. **One dataset for the literature comparison.**
   * KU Leuven and SED are external checks of the tool's own term-forward evaluation.
   * No published result under a matching protocol was found for them.
5. **Demographics policy.**
   * The "with protected" rows are a measurement device for like-for-like comparison.
   * The tool does not use protected attributes, and this comparison is not a reason to add them.
6. **Calibration claims.** Calibration claims depend on the calibration design (§4). A random holdout from the training years over-states how well calibrated the probabilities will be on the next year.

## 9. Reproducibility

* **Code:** package `studentpred` in `Model/`.
* **Commands:**
  * Replica: `python -m studentpred replicate --only opus_cv frontiers_pool frontiers_temporal --pool deployed --fold-seed 2026 --seed-offset 2026`
  * Verdicts: `python experiments/phase5_confirm.py <run dir> PHASE5_CONFIRM.json`
  * Retrain check: `python experiments/phase5_retrain.py PHASE5_RETRAIN.json`
* **Freeze:**
  * file: `PHASE5_FREEZE.json`
  * combined hash: `4683eca4f24aef2cde72e31b6bad05f79265c67589d5d7032bc596ddff3ee130`
  * environment: Python 3.14, numpy 2.4.1, pandas 2.3.3, scikit-learn 1.8.0, lightgbm 4.7.0
* **Artifacts:**
  * replica run: `Model/artifacts/benchmarks/oulad-replica-20261105T173202Z`
  * deployed models: `oulad-20261028T060005Z`, `kuleuven-20261028T055813Z`, `sed-20261028T061933Z`
* **Phase records:** every phase, including the two changes not adopted, is in `research/experiments/`:
  * TARGETS
  * PHASE2_REPLICA
  * PHASE3_DIAGNOSTICS
  * PHASE4 and PHASE4B results
  * PHASE5 plan and results

## References

1. Kassim, Azizul and Ahmad Fuaad (2025). Student Engagement Dataset (SED). IEEE Access 13, 23607-23617. doi:10.1109/ACCESS.2025.3531102
2. Kuzilek, Hlosta and Zdrahal (2017). Open University Learning Analytics dataset. Scientific Data 4, 170171. doi:10.1038/sdata.2017.171
3. Lê, Abel and Laforge (2026). Preprint ("LEAP"). arXiv:2605.25794 (not used as a target).
4. Oğul and Balcıoğlu (2026). Early identification of at-risk students in online learning environments: a learning analytics approach using machine learning models. OPUS Journal of Society Research 23, e1948539. doi:10.26466/opusjsr.1948539
5. Tiukhova, Van Landuyt, Baesens and Snoeck (2026). Open data, private learners. Scientific Data 13, 548. doi:10.1038/s41597-026-06821-3
6. Wu, Jia and Pham (2026). Early warning of academic risk from the first four weeks of online learning activity and assessment performance: a leakage-controlled, demographic-data-minimizing study on the OULAD benchmark. Frontiers in Education 11, 1917092. doi:10.3389/feduc.2026.1917092
7. Zhu, Shi, Chen and Wang (2026). An explainable early warning system ... time-windowing and SHAP. iJET 21(04) (abstract only, not used as a target).
