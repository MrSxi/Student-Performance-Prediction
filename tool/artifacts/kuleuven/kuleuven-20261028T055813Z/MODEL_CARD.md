# Model card: kuleuven (kuleuven-20261028T055813Z)

> **PUBLIC-DATA DEMONSTRATION.** Trained on a public dataset whose outcomes are not AURAK GPA or letter grades. Results do not establish how a model would perform on AURAK students.

> **DEVELOPMENT TEST.** DEVELOPMENT TEST: the held-out test term was inspected while the method was being built (design changes were made after looking at test-term behaviour), so these test metrics are optimistic. A confirmatory result needs a frozen method scored once on data nobody has inspected.

## 1. Intended use (TRIPOD+AI: title, objectives)
Advisory early-warning support at fixed term checkpoints. Every flag must be reviewed by a human advisor before any outreach. Not for admission, grading, discipline or any automated decision.

## 2. Data source and participants

- Dataset: kuleuven (Zenodo 17087849 v1); mode: public
- Provenance: KU Leuven (Belgium) first-year Accountancy and Global Economics, 2018-19 to 2020-21, blended learning.
- Licence: Dataset CC BY 4.0 (Zenodo); article CC BY-NC-ND 4.0. Raw data are not redistributed.
- Split (term-forward): train terms 1819-S1, 1819-S2; calibration/selection term(s) 1920-S1, 1920-S2; held-out test term(s) 2021-S1, 2021-S2. Students may appear in more than one term; their earlier-term records are past information. Test results are also reported separately for new and returning students.
- Note: 1819: 4 duplicate course participation rows (merged LMS pages) dropped.
- Note: 1819: 1 rows where the first-attempt grade bin and PASSED_FIRST_ATTEMPT disagree; the grade bin is used.
- Note: 1819: 609 USER_IDs occur in both courses; their first-attempt fail flags correlate at r = -0.005, so IDs are treated as separate students in each course (no cross-course prior).
- Note: 1920: 6 duplicate course participation rows (merged LMS pages) dropped.
- Note: 1920: 524 USER_IDs occur in both courses; their first-attempt fail flags correlate at r = 0.056, so IDs are treated as separate students in each course (no cross-course prior).
- Note: 2021: 2 duplicate course participation rows (merged LMS pages) dropped.
- Note: 2021: 510 USER_IDs occur in both courses; their first-attempt fail flags correlate at r = 0.024, so IDs are treated as separate students in each course (no cross-course prior).
- Note: 36339 weekly activity rows from users without a participation record were dropped.
- Note: External check only: KU Leuven outcomes are binned exam grades, not AURAK GPA or letter grades.
- Note: 2020-21 was taught online during COVID-19 (deliberate distribution-shift test).

## 3. Outcomes

| Target | Support | Definition / reason |
|---|---|---|
| term_gpa | not supported | KU Leuven data contain binned course exam grades only; no GPA. |
| letter | proxy | PROXY: first-attempt exam grade bin, Fail(0-6) < Able to Push(7-9) < Borderline(10-12) < Pass(13-15) < Excellent(16-20), among students who sat the exam. |
| risk_fw | proxy | Not passing the course at the first exam attempt (grade below 10/20 or absent). No withdrawal records exist in this dataset. |
| risk_gpa | not supported | No GPA in this dataset. |
| score_proxy | not supported | Exam grades are released only as bins. |

Risk event at training: Not passing the course at the first exam attempt (grade below 10/20 or absent). No withdrawal records exist in this dataset.

## 4. Predictors and timing
Checkpoints: weeks [0, 4, 8, 12, 16]; cut-off = end of week k (day 7k-1), but never inside an offering's final-exam period (features stop the day before it). Coursework scores count only once released (release lags by assessment kind: none). Withdrawal deadline setting: week 8 (user_reported_unconfirmed). Dataset note: Weeks are counted from each course's official start date (course_info.json). Global Economics spans 15 calendar weeks including the Easter break; Accountancy exams start in week 14, Global Economics exams in week 16. Feature cut-offs stop the day before each course's exam period, so the Accountancy week-16 checkpoint uses data up to the end of week 13.

Protected attributes are used only for the subgroup audit, never as inputs. Missing values: trees use them natively; linear models use training medians plus missing-value indicators.

## 5. Analysis

- Ladder per checkpoint and head: B0 explicit baseline, B1 interpretable model, C1 gradient boosting (lightgbm, with monotone constraints). Selection on the calibration term only. A model qualifies only if it shows skill there (risk: ROC-AUC above 0.5, PR-AUC above the base rate and an accepted calibrator; grades: QWK above 0; regression: lower MAE than the training mean). Among qualifying models C1 must beat the simpler ones by a margin, then B1 must beat B0. Risk heads then try E1 (average of the calibrated B1 and C1 probabilities) and E2 (average of the calibrated B1, C1 and a random forest); each replaces the current choice only if it beats it by the margin. If none qualifies, B0 is kept, flagged 'no demonstrated skill', and individual predictions are withheld.
- Feature sets: from week 1, each head is also fitted with richer weekly features (click patterns, days since last activity, late submissions, standing among classmates). They are kept only if they beat the standard features by the same margin on the calibration term.
- Intervals: split-conformal (B0/B1) or conformalized quantile regression (C1) on the calibration term.
- Risk probabilities: class weights in training, then Platt/isotonic recalibration on the calibration term. Isotonic needs at least 10 distinct levels (else Platt); Platt needs a positive slope (else left uncalibrated).
- Predicted grade (one grade from the probabilities): **argmax**, chosen once for the dataset on the calibration term (mean calibration QWK of B1 and C1: argmax 0.260, median 0.182, expected 0.134); a rule other than argmax is used only if it beats argmax by the margin. QWK, exact and within-one accuracy, the confusion matrix and grade model selection use this rule.
- Grade probabilities (B1, C1): temperature scaling on the calibration term (one parameter, fitted on log loss). A learned grade model qualifies only if its QWK is above 0 and its calibrated log loss beats the baseline grade mix (B0).
- 95% intervals: student-cluster bootstrap on the test term; the selected risk model has intervals for every reported metric. Capacity metrics apply the advisor capacity within each term, as the dashboard does.

## 6. Results on the held-out test term (per checkpoint)

### Week 0 (cut-off day -1; population {'train': 1495, 'calibration': 1386, 'test': 1399})

**At-risk (fail or withdrawal after the checkpoint)** - selected **B0**: No model showed skill on the calibration term (none beat chance or a constant prediction); the B0 baseline is shown but flagged as having no demonstrated skill, and individual predictions are withheld. **No demonstrated skill: individual predictions withheld.**

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 1399 | 0.455 | 0.500 | 0.250 | nan | 0.557 | 0.122 |
| B1 | 1399 | 0.510 | 0.591 | 0.249 | 5.285 | 0.557 | 0.122 |
| C1 | 1399 | 0.455 | 0.500 | 0.255 | nan | 0.557 | 0.122 |
| E1 | 1399 | 0.510 | 0.591 | 0.252 | 10.549 | 0.557 | 0.122 |
| E2 | 1399 | 0.510 | 0.591 | 0.253 | 15.813 | 0.557 | 0.122 |

95% intervals for the selected model: pr_auc [0.430, 0.478]; roc_auc [0.500, 0.500]; brier [0.250, 0.250]; calibration_intercept [-0.293, -0.099]; precision_at_capacity [0.386, 0.529]; recall_at_capacity [0.086, 0.117]; net_benefit_at_threshold [0.240, 0.304]

New vs returning students (selected model, test term): new students: n=1399, events 637, base_rate 0.455, pr_auc 0.455, roc_auc 0.500, brier 0.250, calibration_slope nan; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: not calibrated: no positive relation between scores and outcomes on the calibration term (Platt slope -1.84); C1: not calibrated: no positive relation between scores and outcomes on the calibration term (Platt slope -0.06); RF: not calibrated: no positive relation between scores and outcomes on the calibration term (Platt slope -0.05)

**Letter grade / ordinal outcome** - selected **B0**: No model showed skill on the calibration term (none beat chance or a constant prediction); the B0 baseline is shown but flagged as having no demonstrated skill, and individual predictions are withheld. **No demonstrated skill: individual predictions withheld.**

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 1381 | 0.000 | 0.092 | 0.448 | 0.778 |
| B1 | 1381 | 0.000 | 0.092 | 0.448 | 0.783 |
| C1 | 1381 | 0.000 | 0.092 | 0.448 | 0.786 |

95% intervals for the selected model: qwk [0.000, 0.000]; macro_f1 [0.087, 0.098]; within_one [0.421, 0.471]; brier [0.770, 0.784]; log_loss [1.535, 1.571]; accuracy [0.279, 0.327]

New vs returning students (selected model, test term): new students: n=1381, qwk 0.000, macro_f1 0.092, within_one 0.448; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: temperature 1.77 (calibration log loss 1.598 -> 1.584); C1: temperature 2.07 (calibration log loss 1.610 -> 1.585)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 does not qualify: QWK 0.000 is not above 0; C1 does not qualify: QWK 0.000 is not above 0

### Week 4 (cut-off day 27; population {'train': 1495, 'calibration': 1386, 'test': 1399})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E1) pr_auc 0.5659 vs with weekly patterns (E1) 0.5718 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 1399 | 0.455 | 0.500 | 0.250 | nan | 0.557 | 0.122 |
| B1 | 1399 | 0.607 | 0.668 | 0.242 | 0.186 | 0.714 | 0.157 |
| C1 | 1399 | 0.611 | 0.673 | 0.244 | 0.255 | 0.729 | 0.160 |
| E1 | 1399 | 0.634 | 0.681 | 0.238 | 0.675 | 0.736 | 0.162 |
| E2 | 1399 | 0.641 | 0.686 | 0.240 | 0.728 | 0.729 | 0.160 |

95% intervals for the selected model: pr_auc [0.591, 0.670]; roc_auc [0.651, 0.711]; brier [0.226, 0.250]; calibration_intercept [0.483, 0.685]; calibration_slope [0.493, 0.867]; precision_at_capacity [0.671, 0.814]; recall_at_capacity [0.144, 0.178]; net_benefit_at_threshold [0.233, 0.282]

New vs returning students (selected model, test term): new students: n=1399, events 637, base_rate 0.455, pr_auc 0.634, roc_auc 0.681, brier 0.238, calibration_slope 0.675; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: isotonic (14 levels); C1: isotonic (15 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (21 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not beat the simpler qualifying models by the margin on qwk; B0 did not qualify.

Features: Standard features (B1) qwk 0.2710 vs with weekly patterns (B1) 0.2559 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 1381 | 0.000 | 0.092 | 0.448 | 0.778 |
| B1 | 1381 | 0.288 | 0.248 | 0.562 | 0.787 |
| C1 | 1381 | 0.251 | 0.240 | 0.549 | 0.791 |

95% intervals for the selected model: qwk [0.240, 0.329]; macro_f1 [0.233, 0.272]; within_one [0.537, 0.587]; brier [0.774, 0.798]; log_loss [1.552, 1.608]; accuracy [0.279, 0.326]

New vs returning students (selected model, test term): new students: n=1381, qwk 0.288, macro_f1 0.248, within_one 0.562; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: temperature 0.96 (calibration log loss 1.533 -> 1.533); C1: temperature 3.06 (calibration log loss 1.628 -> 1.583)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.271, log loss 1.533 vs grade mix 1.593; C1 qualifies: QWK 0.230, log loss 1.583 vs grade mix 1.593

### Week 8 (cut-off day 55; population {'train': 1495, 'calibration': 1386, 'test': 1399})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E2**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) beat E1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E2: E1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E2) pr_auc 0.6505 vs with weekly patterns (E1) 0.6569 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 1399 | 0.455 | 0.500 | 0.250 | nan | 0.557 | 0.122 |
| B1 | 1399 | 0.633 | 0.690 | 0.224 | 0.579 | 0.764 | 0.168 |
| C1 | 1399 | 0.623 | 0.686 | 0.237 | 0.434 | 0.736 | 0.162 |
| E1 | 1399 | 0.645 | 0.695 | 0.225 | 0.682 | 0.750 | 0.165 |
| E2 | 1399 | 0.657 | 0.700 | 0.225 | 0.770 | 0.757 | 0.166 |

95% intervals for the selected model: pr_auc [0.618, 0.694]; roc_auc [0.669, 0.724]; brier [0.214, 0.234]; calibration_intercept [0.182, 0.391]; calibration_slope [0.645, 0.904]; precision_at_capacity [0.679, 0.822]; recall_at_capacity [0.150, 0.182]; net_benefit_at_threshold [0.237, 0.294]

New vs returning students (selected model, test term): new students: n=1399, events 637, base_rate 0.455, pr_auc 0.657, roc_auc 0.700, brier 0.225, calibration_slope 0.770; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: isotonic (16 levels); C1: isotonic (20 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (20 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not beat the simpler qualifying models by the margin on qwk; B0 did not qualify.

Features: Standard features (B1) qwk 0.3068 vs with weekly patterns (B1) 0.2809 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 1381 | 0.000 | 0.092 | 0.448 | 0.778 |
| B1 | 1381 | 0.299 | 0.242 | 0.566 | 0.774 |
| C1 | 1381 | 0.287 | 0.243 | 0.576 | 0.781 |

95% intervals for the selected model: qwk [0.251, 0.335]; macro_f1 [0.221, 0.263]; within_one [0.539, 0.588]; brier [0.766, 0.782]; log_loss [1.530, 1.566]; accuracy [0.269, 0.314]

New vs returning students (selected model, test term): new students: n=1381, qwk 0.299, macro_f1 0.242, within_one 0.566; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: temperature 1.71 (calibration log loss 1.578 -> 1.555); C1: temperature 3.44 (calibration log loss 1.634 -> 1.586)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.307, log loss 1.555 vs grade mix 1.593; C1 qualifies: QWK 0.301, log loss 1.586 vs grade mix 1.593

### Week 12 (cut-off day 83; population {'train': 1495, 'calibration': 1386, 'test': 1399})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E1) pr_auc 0.6641 vs with weekly patterns (E1) 0.6716 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 1399 | 0.455 | 0.500 | 0.250 | nan | 0.557 | 0.122 |
| B1 | 1399 | 0.687 | 0.738 | 0.206 | 0.813 | 0.857 | 0.188 |
| C1 | 1399 | 0.698 | 0.745 | 0.205 | 0.964 | 0.843 | 0.185 |
| E1 | 1399 | 0.716 | 0.753 | 0.202 | 1.097 | 0.850 | 0.187 |
| E2 | 1399 | 0.723 | 0.754 | 0.202 | 1.191 | 0.857 | 0.188 |

95% intervals for the selected model: pr_auc [0.681, 0.750]; roc_auc [0.724, 0.778]; brier [0.190, 0.211]; calibration_intercept [0.000, 0.194]; calibration_slope [0.957, 1.261]; precision_at_capacity [0.779, 0.900]; recall_at_capacity [0.172, 0.201]; net_benefit_at_threshold [0.267, 0.323]

New vs returning students (selected model, test term): new students: n=1399, events 637, base_rate 0.455, pr_auc 0.716, roc_auc 0.753, brier 0.202, calibration_slope 1.097; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: isotonic (20 levels); C1: isotonic (23 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (23 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not beat the simpler qualifying models by the margin on qwk; B0 did not qualify.

Features: Standard features (B1) qwk 0.3957 vs with weekly patterns (B1) 0.3615 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 1381 | 0.000 | 0.092 | 0.448 | 0.778 |
| B1 | 1381 | 0.397 | 0.271 | 0.647 | 0.737 |
| C1 | 1381 | 0.367 | 0.259 | 0.633 | 0.763 |

95% intervals for the selected model: qwk [0.352, 0.445]; macro_f1 [0.249, 0.292]; within_one [0.620, 0.672]; brier [0.721, 0.750]; log_loss [1.433, 1.492]; accuracy [0.327, 0.376]

New vs returning students (selected model, test term): new students: n=1381, qwk 0.397, macro_f1 0.271, within_one 0.647; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: temperature 0.90 (calibration log loss 1.478 -> 1.477); C1: temperature 1.75 (calibration log loss 1.585 -> 1.541)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.396, log loss 1.477 vs grade mix 1.593; C1 qualifies: QWK 0.353, log loss 1.541 vs grade mix 1.593

### Week 16 (cut-off day 111; population {'train': 1495, 'calibration': 1386, 'test': 1399})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E2**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) beat E1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E2: E1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E2) pr_auc 0.6735 vs with weekly patterns (E1) 0.6713 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 1399 | 0.455 | 0.500 | 0.250 | nan | 0.557 | 0.122 |
| B1 | 1399 | 0.712 | 0.754 | 0.202 | 0.836 | 0.864 | 0.190 |
| C1 | 1399 | 0.712 | 0.747 | 0.203 | 1.152 | 0.871 | 0.192 |
| E1 | 1399 | 0.733 | 0.757 | 0.199 | 1.217 | 0.864 | 0.190 |
| E2 | 1399 | 0.735 | 0.759 | 0.199 | 1.223 | 0.857 | 0.188 |

95% intervals for the selected model: pr_auc [0.695, 0.765]; roc_auc [0.734, 0.784]; brier [0.189, 0.209]; calibration_intercept [0.114, 0.310]; calibration_slope [1.079, 1.398]; precision_at_capacity [0.793, 0.914]; recall_at_capacity [0.175, 0.206]; net_benefit_at_threshold [0.259, 0.315]

New vs returning students (selected model, test term): new students: n=1399, events 637, base_rate 0.455, pr_auc 0.735, roc_auc 0.759, brier 0.199, calibration_slope 1.223; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: isotonic (20 levels); C1: isotonic (22 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (22 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not beat the simpler qualifying models by the margin on qwk; B0 did not qualify.

Features: Standard features (B1) qwk 0.3998 vs with weekly patterns (B1) 0.3976 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 1381 | 0.000 | 0.092 | 0.448 | 0.778 |
| B1 | 1381 | 0.450 | 0.295 | 0.660 | 0.736 |
| C1 | 1381 | 0.398 | 0.262 | 0.622 | 0.772 |

95% intervals for the selected model: qwk [0.408, 0.491]; macro_f1 [0.272, 0.321]; within_one [0.632, 0.684]; brier [0.725, 0.747]; log_loss [1.440, 1.489]; accuracy [0.327, 0.383]

New vs returning students (selected model, test term): new students: n=1381, qwk 0.450, macro_f1 0.295, within_one 0.660; returning students: n=0 (fewer than 30 rows; not reported)

Calibration checks: B1: temperature 1.08 (calibration log loss 1.488 -> 1.487); C1: temperature 2.62 (calibration log loss 1.606 -> 1.557)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.400, log loss 1.487 vs grade mix 1.593; C1 qualifies: QWK 0.339, log loss 1.557 vs grade mix 1.593

## 7. Limitations

- Public datasets differ from AURAK in population, delivery mode, grading and calendar; no AURAK data were used.
- GPA and letter-grade performance for AURAK can only be established with authorised AURAK records. The GPA head has no real-data validation; the letter-grade and mark heads were tested on real Universiti Malaya grades (SED, LMS data only), where the letter-grade head was weak (kappa 0.08-0.25) and only modestly better than the grade mix in log loss.
- Explanations describe the model's behaviour, not causes; correlations are not interventions.
- Thresholds, tiers and capacity defaults are provisional until set by the advising team.
- Score release lags are assumptions where the data have no release dates.