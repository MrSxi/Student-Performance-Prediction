# Phase 1: the exact targets to beat (5 Nov 2026)

Phase 1 of `PLAN_BEAT_LITERATURE.md`. Each target was read from the paper itself. The verification status of each one is stated.

## 1. Comparator studies

### T1. Oğul & Balcıoğlu (2026), OPUS Journal of Society Research 23, e1948539. doi:10.26466/opusjsr.1948539. **Full text read.**

> Correction: the earlier notes cite this paper as "OPUS 2025". It was published on 12 Aug 2026.

| Item | Their protocol | Ours (benchmark) | Match? |
|---|---|---|---|
| Event | Fail or Withdrawn (vs Pass or Distinction) | Same | yes |
| Population | Registered and not unregistered by the cut-off. Day 28: 27,522 rows (5,055 withdrawn and 16 not-yet-registered excluded) | Same rule, but our adapter first drops 138 rows (45 with no registration date, 93 Withdrawn with no unregistration date). Day 28 under their rule: 27,430 | **no: 92 fewer rows** |
| Cut-off | Records with date ≤ day (days 14, 28, 42, 56). VLE from day -25. Daily resolution | Day ≤ 13 / 27 / 55. VLE stored as weekly totals | **no: one day short, and weekly, not daily** |
| Score timing | Scores visible on submission | `on_submission` variant matches | yes |
| Features | Registration, course, **demographics** (sex, age, region, deprivation and others), prior study, overall/recent/activity-type VLE, recency, active days, completion rate of due assessments, weighted score, late submissions | No protected attributes. Prior education, previous attempts, credits and registration day are used | **no** |
| Split | StratifiedGroupKFold by student, 5 folds. One fold is the test set (5,505 rows) | Random student split 64/16/20, one seed | similar |
| Tuning | Randomized search, 5-fold grouped CV, chosen on ROC-AUC. Selected Gradient Boosting: 300 trees, learning rate 0.08, max depth 2, subsample 0.7 | Fixed small grid plus calibration-term selection | different |

**Their numbers (ROC-AUC):**

| Day | Type of number | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|---|
| 28 | **held-out test**, GB, with demographics | **0.790** [0.777, 0.801] | 0.770 | 0.656 |
| 28 | held-out test, **demographics excluded** | **0.778** | 0.760 | 0.642 |
| 28 | held-out test, assessment scores excluded | 0.762 | 0.743 | 0.629 |
| 28 | course-presentation holdout (CV) | 0.777 ± 0.028 | 0.754 | |
| 14 | **grouped-CV mean ± SD** (not a test score), with demographics | **0.747 ± 0.006** | 0.713 | 0.628 |
| 28 | grouped-CV mean ± SD | 0.792 ± 0.008 | 0.772 | 0.653 |
| 42 | grouped-CV mean ± SD | 0.812 ± 0.004 | 0.791 | 0.673 |
| 56 | **grouped-CV mean ± SD** (not a test score), with demographics | **0.835 ± 0.006** | 0.816 | 0.697 |

Key finding: **the day-14 and day-56 figures previously used as targets are cross-validation means, not held-out tests**, and they include demographics. Removing demographics cost 0.012 at day 28, about the size of our day-56 gap.

### T2. Wu, Jia & Pham (2026), Frontiers in Education 11:1917092. doi:10.3389/feduc.2026.1917092. **Full text read.**

| Item | Their protocol | Ours (benchmark) | Match? |
|---|---|---|---|
| Event | Fail or subsequent Withdrawn | Same | yes |
| Population | Excludes rows unregistered **before** day 28 (5,040). Keeps 18 late registrants and every non-Withdrawn row. 27,553 rows, at-risk 44.2% | 27,461 under their rule (we drop 138 rows earlier; we keep 8 "Fail" rows with early unregistration dates that they exclude) | **no: 92 fewer rows** |
| Cut-off | VLE days -25 to 27; assessments submitted before day 28 | Day ≤ 27 | **yes** |
| Score timing | On submission (sensitivity analysis without scores) | `on_submission` matches | yes |
| Features | 13 behavioural (total clicks, active days, distinct resources and activity types, pre-course clicks and weeks 1-4, trend weeks 3-4 minus 1-2, early submission count, early mean score, no-activity flag) + 9 background (gender, region, highest education, deprivation band, age band, disability, previous attempts, credits, registration date) | No gender, region, deprivation, age or disability | partly |
| Split | GroupShuffleSplit by student 80/20, seed 42 (train 22,035, test 5,518). 10 repeated splits only for robustness of differences | Student split 64/16/20, one seed | similar |
| Tuning | None: fixed LR, RF (300 trees, leaf 5), HistGB defaults. Chosen by 5-fold grouped CV | | |
| Temporal | Train on all 2013 (11,818), test on all 2014 (15,735; 9.3% retakers; CCC has no 2013 run) | `by_year` matches | yes |

**Their numbers (held-out test ROC-AUC):**

| Setting | All 22 features (with protected) | Behaviour only (13) | No scores |
|---|---|---|---|
| In-pool day 28, selected HistGB | **0.7747** [0.7624, 0.7870] | 0.7504 | 0.7381 |
| In-pool day 28, RF | 0.7760 | 0.7457 | |
| Temporal 2013 → 2014, selected RF | **0.7470** [0.7393, 0.7549] | | |
| Temporal 2013 → 2014, HistGB | 0.7352 | 0.7090 | 0.7050 |

They report no figures for other days.

### T3. Zhu, Shi, Chen & Wang (2026), iJET 21(04), "An Explainable Early Warning System ... Time-Windowing and SHAP". **Abstract and landing page only.** Full text: online-journals.org/index.php/i-jet/article/view/62480/17450

Population excludes students withdrawn before the window ends. Student-grouped cross-validation. Outcome label and demographics not confirmed.

| Day | ROC-AUC |
|---|---|
| 14 | 0.7353 |
| 30 | 0.7865 (PR-AUC 0.7652, F1 0.6745) |
| 60 | 0.8154 |

### Not a valid target: Lê, Abel & Laforge (2026), arXiv:2605.25794 (preprint, "LEAP")

They report ROC-AUC 0.8055 at day 28 and 0.8602 at day 56, the highest numbers found. It does not qualify:
1. **Row-level** stratified 80/20 split, not grouped by student.
2. All 32,593 enrolments are listed, and nothing says students already withdrawn before the cut-off are removed. Such students are easy to predict, which inflates AUC.
3. It is not peer-reviewed.

Phase 2 can replicate this protocol to measure how much of their figure comes from these choices.

### Also seen, not used
GitHub projects (non-peer-reviewed), and arXiv 2604.08870 (a survival benchmark with a different task).

> **Superseded by Phase 2** (`PHASE2_REPLICA.md`). Those are the exact-protocol results:
> * a tie with OPUS at days 28-56;
> * ahead of Frontiers' random split even without protected attributes;
> * a tie on Frontiers' 2013 → 2014 split;
> * behind only at OPUS day 14 without demographics.
>
> The table below is kept as the pre-replica estimate.

## 2. Where we stand against each verified target

Ours = the model the tool's rule selects, from the latest benchmark (`artifacts/benchmarks/oulad-literature-20261028T055234Z`), with scores visible on submission and **no protected attributes**.

| Target | Their value | Ours | Same conditions? | Verdict |
|---|---|---|---|---|
| T2 in-pool day 28 (all features incl. protected) | 0.7747 | 0.785 [0.772, 0.796] | cut-off yes; protected features no (we use fewer); population -92 rows; different seed | tie (point estimate +0.010) |
| T2 temporal 2013 → 2014 | 0.7470 | 0.750 [0.743, 0.758] | yes except protected features | tie (+0.003) |
| T1 day-28 test, with demographics | 0.790 | 0.785 (day ≤ 27) | one day short; we use no demographics | tie |
| T1 day-28 test, demographics excluded | 0.778 | 0.785 (day ≤ 27) | closest match; one day short | tie (+0.007 with one day less data) |
| T1 day 14 (CV mean) | 0.747 ± 0.006 | 0.734 (day ≤ 13, test) | CV vs test; demographics; one day short | behind (-0.013) |
| T1 day 56 (CV mean) | 0.835 ± 0.006 | 0.822 (day ≤ 55, test) | CV vs test; demographics; one day short | behind (-0.013); demographics alone were worth 0.012 at day 28 |
| T3 day 14 (CV) | 0.7353 | 0.734 (day ≤ 13) | abstract only | tie |
| T3 day 30 (CV) | 0.7865 | 0.785 (day ≤ 27) | 3 days short | tie |
| T3 day 60 (CV) | 0.8154 | 0.822 (day ≤ 55) | 5 days short | ahead (+0.007), but abstract only |

## 3. What Phase 2 (the replica harness) must change

1. **Population:** add a replica option that keeps all 32,593 enrolments. Keep rows with no registration date as registered. Keep Withdrawn rows with no unregistration date as still enrolled, with event = 1. Apply each paper's exclusion rule exactly: OPUS uses "unregistered ≤ day, or registered after the day"; Frontiers uses "unregistered < 28, any final result". Target counts: 27,522 (T1, day 28), 28,061 (T1, day 14), 26,513 (T1, day 56), 27,553 (T2).
2. **Cut-offs:** daily VLE resolution from `studentVle.csv`, so OPUS's "≤ day" cut-offs (14, 28, 56) can be reproduced exactly. Frontiers' "< 28" already matches our day 27.
3. **Same evaluation type:**
   * for T1 at days 14 and 56, report the 5-fold student-grouped CV mean ± SD (as they do) as well as a held-out test;
   * for T2, run 10 repeated GroupShuffleSplit 80/20 seeds and report the mean and range.
4. **Feature policy rows:** report each target twice:
   * (a) our policy, no protected attributes;
   * (b) a benchmark-only variant with their exact protected attributes, to measure how much of each gap they explain.

   The tool itself keeps excluding them.
5. **LEAP replica:** run the arXiv protocol (row-level split, all enrolments) once, only to measure its inflation. Never use it as a target.

## 4. Revised headline targets for "beat" (tightened from the plan)

* **Primary (clean, fully verified, test-set):**
  * T2 in-pool day 28: 0.7747;
  * T2 temporal 2013 → 2014: 0.7470;
  * T1 day-28 test: 0.790 with demographics, 0.778 without.
* **Secondary (CV-based):** T1 day 14 (0.747) and day 56 (0.835), compared with our own 5-fold grouped CV under their exact cut-off and population.
* **Claim wording:** "beat" only if, under matched conditions, our mean over repeated splits exceeds the target and the lower 95% bound is above it (plan §1). A win achieved without protected attributes against a target that used them is reported as such.
