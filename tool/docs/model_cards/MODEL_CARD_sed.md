# Model card: sed (sed-20261028T061933Z)

> **PUBLIC-DATA DEMONSTRATION.** Trained on a public dataset whose outcomes are not AURAK GPA or letter grades. Results do not establish how a model would perform on AURAK students.

> **DEVELOPMENT TEST.** DEVELOPMENT TEST: the held-out test term was inspected while the method was being built (design changes were made after looking at test-term behaviour), so these test metrics are optimistic. A confirmatory result needs a frozen method scored once on data nobody has inspected.

## 1. Intended use (TRIPOD+AI: title, objectives)
Advisory early-warning support at fixed term checkpoints. Every flag must be reviewed by a human advisor before any outreach. Not for admission, grading, discipline or any automated decision.

## 2. Data source and participants

- Dataset: sed (SED GitHub main (grades) + Student_log.csv (Google Drive), retrieved 21 Oct 2026); mode: public
- Provenance: Universiti Malaya (Malaysia) Moodle VLE, semester II 2018-19, all faculties; LMS activity with final marks and letter grades.
- Licence: BSD-3-Clause (Kassim, Azizul & Ahmad Fuaad 2025). Raw data stay in data/raw and are not redistributed.
- Split (term-forward): whole courses held out within one term: 1387 training courses; 512 calibration/selection courses; 443 held-out test courses. Students may appear in more than one term; their earlier-term records are past information. Test results are also reported separately for new and returning students.
- Note: Excluded 440 withdrawals (W, W1, W2, WP): SED has no withdrawal dates, so they cannot be placed at a checkpoint.
- Note: Excluded 1270 enrollments with a non-letter outcome {'P': 466, 'S': 349, 'missing': 246, 'CN': 120, 'R': 75, 'U': 9, 'I': 5} (pass/fail-type, incomplete or missing).
- Note: 88379 of 90089 enrollments have a letter grade; 99.4% of them match the mark band implied by their mark (A+ from 89.5, A 79.5, A- 74.5 ... D 34.5, F below). Letters are used as recorded.
- Note: Activity log: 12,139,424 rows; 11,551,716 belong to letter-graded enrollments and were kept; 56,714 grading events (teacher actions) were dropped. Timestamps were converted from UTC to Malaysia time.
- Note: External check only: SED grades are Universiti Malaya grades, not AURAK GPA or letter grades.
- Note: Single semester: whole courses are held out for calibration and test; there is no later-term test.

## 3. Outcomes

| Target | Support | Definition / reason |
|---|---|---|
| term_gpa | not supported | SED has one semester, no credits and no GPA records; not supported by this dataset. |
| letter | external | Final letter grade at Universiti Malaya (F < D < D+ < C- < C < C+ < B- < B < B+ < A- < A < A+). Real grades, but on UM's scale, not AURAK's; withdrawals and non-letter outcomes excluded. |
| risk_fw | external | Final grade F at Universiti Malaya. Withdrawals are not included: SED has no withdrawal dates. |
| risk_gpa | not supported | No GPA in this dataset. |
| score_proxy | external | Final course mark (0-100, 'formatted agreed mark') at Universiti Malaya. A real mark, not a proxy, but from another institution. |

Risk event at training: Final grade F at Universiti Malaya. Withdrawals are not included: SED has no withdrawal dates.

## 4. Predictors and timing
Checkpoints: weeks [0, 4, 8, 12, 16]; cut-off = end of week k (day 7k-1), but never inside an offering's final-exam period (features stop the day before it). Coursework scores count only once released (release lags by assessment kind: none). Withdrawal deadline setting: week 8 (user_reported_unconfirmed). Dataset note: Weeks counted from Mon 18 Feb 2019. Mid-semester break in week 9 (15-21 Apr); 14 teaching weeks end 2 Jun; holiday week 3-9 Jun; final exams from 10 Jun (exam_start_day 112). Dates inferred from the activity log and UM's semester structure.

Protected attributes are used only for the subgroup audit, never as inputs. Missing values: trees use them natively; linear models use training medians plus missing-value indicators.

## 5. Analysis

- Ladder per checkpoint and head: B0 explicit baseline, B1 interpretable model, C1 gradient boosting (lightgbm, with monotone constraints). Selection on the calibration term only. A model qualifies only if it shows skill there (risk: ROC-AUC above 0.5, PR-AUC above the base rate and an accepted calibrator; grades: QWK above 0; regression: lower MAE than the training mean). Among qualifying models C1 must beat the simpler ones by a margin, then B1 must beat B0. Risk heads then try E1 (average of the calibrated B1 and C1 probabilities) and E2 (average of the calibrated B1, C1 and a random forest); each replaces the current choice only if it beats it by the margin. If none qualifies, B0 is kept, flagged 'no demonstrated skill', and individual predictions are withheld.
- Feature sets: from week 1, each head is also fitted with richer weekly features (click patterns, days since last activity, late submissions, standing among classmates). They are kept only if they beat the standard features by the same margin on the calibration term.
- Intervals: split-conformal (B0/B1) or conformalized quantile regression (C1) on the calibration term.
- Risk probabilities: class weights in training, then Platt/isotonic recalibration on the calibration term. Isotonic needs at least 10 distinct levels (else Platt); Platt needs a positive slope (else left uncalibrated).
- Predicted grade (one grade from the probabilities): **expected**, chosen once for the dataset on the calibration term (mean calibration QWK of B1 and C1: argmax 0.145, median 0.230, expected 0.231); a rule other than argmax is used only if it beats argmax by the margin. QWK, exact and within-one accuracy, the confusion matrix and grade model selection use this rule.
- Grade probabilities (B1, C1): temperature scaling on the calibration term (one parameter, fitted on log loss). A learned grade model qualifies only if its QWK is above 0 and its calibrated log loss beats the baseline grade mix (B0).
- 95% intervals: student-cluster bootstrap on the test term; the selected risk model has intervals for every reported metric. Capacity metrics apply the advisor capacity within each term, as the dashboard does.

## 6. Results on the held-out test term (per checkpoint)

### Week 0 (cut-off day -1; population {'train': 52825, 'calibration': 17497, 'test': 18057})

**At-risk (fail or withdrawal after the checkpoint)** - selected **B1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat B1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) did not beat B1 by the margin on pr_auc; c1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 18057 | 0.011 | 0.500 | 0.010 | nan | 0.007 | 0.068 |
| B1 | 18057 | 0.032 | 0.753 | 0.010 | 1.130 | 0.039 | 0.374 |
| C1 | 18057 | 0.030 | 0.704 | 0.010 | 1.156 | 0.033 | 0.311 |
| E1 | 18057 | 0.033 | 0.744 | 0.010 | 1.378 | 0.039 | 0.374 |
| E2 | 18057 | 0.031 | 0.746 | 0.010 | 1.468 | 0.037 | 0.353 |

95% intervals for the selected model: pr_auc [0.026, 0.042]; roc_auc [0.722, 0.784]; brier [0.009, 0.012]; calibration_intercept [-0.200, 0.120]; calibration_slope [0.987, 1.284]; precision_at_capacity [0.032, 0.050]; recall_at_capacity [0.325, 0.465]; net_benefit_at_threshold [0.000, 0.000]

New vs returning students (selected model, test term): new students: n=355, events 6, base_rate 0.017, pr_auc 0.021, roc_auc 0.570, brier 0.018, calibration_slope 0.375; returning students: n=17702, events 184, base_rate 0.010, pr_auc 0.037, roc_auc 0.758, brier 0.010, calibration_slope 1.298

Calibration checks: B1: Platt (slope 0.93); C1: Platt (slope 0.50); E1: average of the calibrated B1 and C1 probabilities; RF: Platt (slope 1.02); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on qwk.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 18057 | 0.000 | 0.022 | 0.434 | 0.831 |
| B1 | 18057 | 0.249 | 0.087 | 0.592 | 0.796 |
| C1 | 18057 | 0.252 | 0.084 | 0.584 | 0.792 |

95% intervals for the selected model: qwk [0.243, 0.261]; macro_f1 [0.082, 0.087]; within_one [0.577, 0.592]; brier [0.789, 0.795]; log_loss [1.866, 1.901]; accuracy [0.230, 0.242]

New vs returning students (selected model, test term): new students: n=355, qwk 0.110, macro_f1 0.061, within_one 0.499; returning students: n=17702, qwk 0.255, macro_f1 0.085, within_one 0.586

Calibration checks: B1: temperature 0.97 (calibration log loss 1.877 -> 1.876); C1: temperature 1.06 (calibration log loss 1.882 -> 1.881)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.201, log loss 1.876 vs grade mix 1.945; C1 qualifies: QWK 0.211, log loss 1.881 vs grade mix 1.945

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 18057 | 9.873 | 13.027 | 0.770 | 28.113 |
| B1 | 18057 | 8.719 | 12.025 | 0.802 | 27.104 |
| C1 | 18057 | 8.589 | 12.171 | 0.802 | 26.992 |

95% intervals for the selected model: mae [8.451, 8.728]; rmse [11.882, 12.489]; coverage [0.796, 0.808]; mean_width [26.869, 27.110]; r2 [0.115, 0.138]

New vs returning students (selected model, test term): new students: n=355, mae 10.270, rmse 15.071, coverage 0.668; returning students: n=17702, mae 8.556, rmse 12.105, coverage 0.805

### Week 4 (cut-off day 27; population {'train': 52825, 'calibration': 17497, 'test': 18057})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E1) pr_auc 0.0553 vs with weekly patterns (B1) 0.0413 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 18057 | 0.011 | 0.500 | 0.010 | nan | 0.007 | 0.068 |
| B1 | 18057 | 0.043 | 0.766 | 0.010 | 1.152 | 0.041 | 0.389 |
| C1 | 18057 | 0.065 | 0.769 | 0.010 | 1.232 | 0.041 | 0.389 |
| E1 | 18057 | 0.060 | 0.785 | 0.010 | 1.384 | 0.043 | 0.411 |
| E2 | 18057 | 0.064 | 0.780 | 0.010 | 1.569 | 0.042 | 0.400 |

95% intervals for the selected model: pr_auc [0.041, 0.086]; roc_auc [0.749, 0.820]; brier [0.009, 0.012]; calibration_intercept [-0.175, 0.139]; calibration_slope [1.201, 1.581]; precision_at_capacity [0.032, 0.052]; recall_at_capacity [0.331, 0.490]; net_benefit_at_threshold [0.000, 0.000]

New vs returning students (selected model, test term): new students: n=355, events 6, base_rate 0.017, pr_auc 0.036, roc_auc 0.608, brier 0.017, calibration_slope 0.787; returning students: n=17702, events 184, base_rate 0.010, pr_auc 0.068, roc_auc 0.788, brier 0.010, calibration_slope 1.465

Calibration checks: B1: Platt (slope 0.85); C1: Platt (slope 0.53); E1: average of the calibrated B1 and C1 probabilities; RF: Platt (slope 0.53); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not qualify on the calibration term (see the qualification notes); B0 did not qualify.

Features: Standard features (B1) qwk 0.1046 vs with weekly patterns (B1) 0.1013 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 18057 | 0.000 | 0.022 | 0.434 | 0.831 |
| B1 | 18057 | 0.270 | 0.092 | 0.611 | 0.794 |
| C1 | 18057 | 0.314 | 0.092 | 0.587 | 0.796 |

95% intervals for the selected model: qwk [0.260, 0.280]; macro_f1 [0.090, 0.094]; within_one [0.605, 0.618]; brier [0.790, 0.797]; log_loss [1.853, 1.881]; accuracy [0.239, 0.251]

New vs returning students (selected model, test term): new students: n=355, qwk 0.136, macro_f1 0.073, within_one 0.521; returning students: n=17702, qwk 0.273, macro_f1 0.092, within_one 0.613

Calibration checks: B1: temperature 0.98 (calibration log loss 1.878 -> 1.877); C1: temperature 1.24 (calibration log loss 1.976 -> 1.961)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.211, log loss 1.877 vs grade mix 1.945; C1 does not qualify: log loss 1.961 is not below the grade mix's 1.945

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 8.6834 vs with weekly patterns (C1) 8.6990 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 18057 | 9.873 | 13.027 | 0.770 | 28.113 |
| B1 | 18057 | 8.600 | 11.874 | 0.811 | 27.381 |
| C1 | 18057 | 8.410 | 11.883 | 0.814 | 27.038 |

95% intervals for the selected model: mae [8.283, 8.545]; rmse [11.590, 12.200]; coverage [0.809, 0.820]; mean_width [26.933, 27.149]; r2 [0.155, 0.179]

New vs returning students (selected model, test term): new students: n=355, mae 10.063, rmse 14.877, coverage 0.710; returning students: n=17702, mae 8.376, rmse 11.815, coverage 0.817

### Week 8 (cut-off day 55; population {'train': 52825, 'calibration': 17497, 'test': 18057})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E1) pr_auc 0.0800 vs with weekly patterns (E1) 0.0815 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 18057 | 0.011 | 0.500 | 0.010 | nan | 0.007 | 0.068 |
| B1 | 18057 | 0.066 | 0.809 | 0.010 | 1.155 | 0.050 | 0.479 |
| C1 | 18057 | 0.130 | 0.799 | 0.010 | 1.326 | 0.045 | 0.432 |
| E1 | 18057 | 0.108 | 0.821 | 0.010 | 1.440 | 0.051 | 0.484 |
| E2 | 18057 | 0.117 | 0.810 | 0.010 | 1.609 | 0.051 | 0.484 |

95% intervals for the selected model: pr_auc [0.073, 0.158]; roc_auc [0.791, 0.848]; brier [0.009, 0.012]; calibration_intercept [-0.161, 0.149]; calibration_slope [1.267, 1.621]; precision_at_capacity [0.041, 0.061]; recall_at_capacity [0.413, 0.568]; net_benefit_at_threshold [0.000, 0.000]

New vs returning students (selected model, test term): new students: n=355, events 6, base_rate 0.017, pr_auc 0.054, roc_auc 0.639, brier 0.017, calibration_slope 0.822; returning students: n=17702, events 184, base_rate 0.010, pr_auc 0.134, roc_auc 0.825, brier 0.010, calibration_slope 1.554

Calibration checks: B1: Platt (slope 0.93); C1: Platt (slope 0.67); E1: average of the calibrated B1 and C1 probabilities; RF: Platt (slope 0.64); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not qualify on the calibration term (see the qualification notes); B0 did not qualify.

Features: Standard features (B1) qwk 0.1193 vs with weekly patterns (B1) 0.1215 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 18057 | 0.000 | 0.022 | 0.434 | 0.831 |
| B1 | 18057 | 0.266 | 0.093 | 0.614 | 0.794 |
| C1 | 18057 | 0.311 | 0.092 | 0.591 | 0.797 |

95% intervals for the selected model: qwk [0.257, 0.275]; macro_f1 [0.090, 0.095]; within_one [0.605, 0.619]; brier [0.791, 0.798]; log_loss [1.851, 1.880]; accuracy [0.239, 0.252]

New vs returning students (selected model, test term): new students: n=355, qwk 0.157, macro_f1 0.067, within_one 0.521; returning students: n=17702, qwk 0.268, macro_f1 0.093, within_one 0.615

Calibration checks: B1: temperature 0.97 (calibration log loss 1.871 -> 1.870); C1: temperature 1.21 (calibration log loss 1.973 -> 1.961)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.219, log loss 1.870 vs grade mix 1.945; C1 does not qualify: log loss 1.961 is not below the grade mix's 1.945

**Coursework score proxy** - selected **B1**: C1 did not beat the simpler qualifying models by the margin on mae; B0 did not qualify.

Features: Standard features (B1) mae 8.7176 vs with weekly patterns (B1) 8.7422 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 18057 | 9.873 | 13.027 | 0.770 | 28.113 |
| B1 | 18057 | 8.589 | 11.855 | 0.807 | 27.240 |
| C1 | 18057 | 8.464 | 11.937 | 0.797 | 26.280 |

95% intervals for the selected model: mae [8.461, 8.717]; rmse [11.569, 12.162]; coverage [0.802, 0.812]; mean_width [27.239, 27.240]; r2 [0.162, 0.181]

New vs returning students (selected model, test term): new students: n=355, mae 11.093, rmse 15.268, coverage 0.679; returning students: n=17702, mae 8.539, rmse 11.777, coverage 0.810

### Week 12 (cut-off day 83; population {'train': 52825, 'calibration': 17497, 'test': 18057})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E1) pr_auc 0.1613 vs with weekly patterns (E1) 0.1823 on the calibration term: weekly patterns kept, because they beat the standard set by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 18057 | 0.011 | 0.500 | 0.010 | nan | 0.007 | 0.068 |
| B1 | 18057 | 0.104 | 0.831 | 0.010 | 1.111 | 0.058 | 0.547 |
| C1 | 18057 | 0.172 | 0.804 | 0.010 | 1.074 | 0.056 | 0.532 |
| E1 | 18057 | 0.164 | 0.829 | 0.010 | 1.238 | 0.059 | 0.558 |
| E2 | 18057 | 0.163 | 0.834 | 0.010 | 1.393 | 0.058 | 0.553 |

95% intervals for the selected model: pr_auc [0.108, 0.228]; roc_auc [0.797, 0.858]; brier [0.008, 0.011]; calibration_intercept [-0.171, 0.138]; calibration_slope [1.080, 1.384]; precision_at_capacity [0.047, 0.069]; recall_at_capacity [0.479, 0.624]; net_benefit_at_threshold [0.000, 0.001]

New vs returning students (selected model, test term): new students: n=355, events 6, base_rate 0.017, pr_auc 0.137, roc_auc 0.738, brier 0.017, calibration_slope 0.913; returning students: n=17702, events 184, base_rate 0.010, pr_auc 0.191, roc_auc 0.832, brier 0.010, calibration_slope 1.313

Calibration checks: B1: Platt (slope 0.99); C1: Platt (slope 0.74); E1: average of the calibrated B1 and C1 probabilities; RF: Platt (slope 0.72); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not qualify on the calibration term (see the qualification notes); B0 did not qualify.

Features: Standard features (B1) qwk 0.1355 vs with weekly patterns (B1) 0.1336 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 18057 | 0.000 | 0.022 | 0.434 | 0.831 |
| B1 | 18057 | 0.269 | 0.090 | 0.614 | 0.795 |
| C1 | 18057 | 0.314 | 0.093 | 0.590 | 0.801 |

95% intervals for the selected model: qwk [0.261, 0.278]; macro_f1 [0.088, 0.093]; within_one [0.607, 0.621]; brier [0.791, 0.798]; log_loss [1.851, 1.880]; accuracy [0.234, 0.245]

New vs returning students (selected model, test term): new students: n=355, qwk 0.153, macro_f1 0.061, within_one 0.515; returning students: n=17702, qwk 0.272, macro_f1 0.091, within_one 0.616

Calibration checks: B1: temperature 0.97 (calibration log loss 1.863 -> 1.863); C1: temperature 1.24 (calibration log loss 1.974 -> 1.959)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.231, log loss 1.863 vs grade mix 1.945; C1 does not qualify: log loss 1.959 is not below the grade mix's 1.945

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 8.5716 vs with weekly patterns (B1) 8.6697 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 18057 | 9.873 | 13.027 | 0.770 | 28.113 |
| B1 | 18057 | 8.617 | 11.839 | 0.801 | 26.958 |
| C1 | 18057 | 8.535 | 11.925 | 0.792 | 26.237 |

95% intervals for the selected model: mae [8.403, 8.663]; rmse [11.616, 12.214]; coverage [0.786, 0.799]; mean_width [26.107, 26.347]; r2 [0.149, 0.173]

New vs returning students (selected model, test term): new students: n=355, mae 9.438, rmse 14.131, coverage 0.727; returning students: n=17702, mae 8.517, rmse 11.877, coverage 0.794

### Week 16 (cut-off day 111; population {'train': 52825, 'calibration': 17497, 'test': 18057})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

Features: Standard features (E1) pr_auc 0.2386 vs with weekly patterns (E1) 0.2695 on the calibration term: weekly patterns kept, because they beat the standard set by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 18057 | 0.011 | 0.500 | 0.010 | nan | 0.007 | 0.068 |
| B1 | 18057 | 0.160 | 0.817 | 0.010 | 0.997 | 0.057 | 0.542 |
| C1 | 18057 | 0.220 | 0.814 | 0.009 | 0.997 | 0.056 | 0.532 |
| E1 | 18057 | 0.229 | 0.830 | 0.009 | 1.131 | 0.059 | 0.558 |
| E2 | 18057 | 0.221 | 0.821 | 0.009 | 1.215 | 0.059 | 0.563 |

95% intervals for the selected model: pr_auc [0.164, 0.292]; roc_auc [0.797, 0.860]; brier [0.008, 0.011]; calibration_intercept [-0.172, 0.140]; calibration_slope [1.000, 1.253]; precision_at_capacity [0.048, 0.070]; recall_at_capacity [0.491, 0.623]; net_benefit_at_threshold [0.001, 0.002]

New vs returning students (selected model, test term): new students: n=355, events 6, base_rate 0.017, pr_auc 0.429, roc_auc 0.802, brier 0.014, calibration_slope 1.287; returning students: n=17702, events 184, base_rate 0.010, pr_auc 0.230, roc_auc 0.831, brier 0.009, calibration_slope 1.159

Calibration checks: B1: Platt (slope 1.00); C1: Platt (slope 0.65); E1: average of the calibrated B1 and C1 probabilities; RF: Platt (slope 0.76); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on qwk.

Features: Standard features (C1) qwk 0.2346 vs with weekly patterns (B1) 0.1424 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 18057 | 0.000 | 0.022 | 0.434 | 0.831 |
| B1 | 18057 | 0.271 | 0.087 | 0.610 | 0.795 |
| C1 | 18057 | 0.295 | 0.075 | 0.568 | 0.803 |

95% intervals for the selected model: qwk [0.285, 0.305]; macro_f1 [0.073, 0.078]; within_one [0.560, 0.575]; brier [0.799, 0.806]; log_loss [1.956, 1.996]; accuracy [0.181, 0.193]

New vs returning students (selected model, test term): new students: n=355, qwk 0.252, macro_f1 0.057, within_one 0.479; returning students: n=17702, qwk 0.296, macro_f1 0.076, within_one 0.569

Calibration checks: B1: temperature 0.98 (calibration log loss 1.864 -> 1.863); C1: temperature 1.25 (calibration log loss 1.953 -> 1.937)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.234, log loss 1.863 vs grade mix 1.945; C1 qualifies: QWK 0.269, log loss 1.937 vs grade mix 1.945

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 8.5522 vs with weekly patterns (C1) 8.5099 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 18057 | 9.873 | 13.027 | 0.770 | 28.113 |
| B1 | 18057 | 8.612 | 11.807 | 0.800 | 26.861 |
| C1 | 18057 | 8.442 | 11.736 | 0.791 | 26.369 |

95% intervals for the selected model: mae [8.314, 8.573]; rmse [11.431, 12.032]; coverage [0.785, 0.797]; mean_width [26.231, 26.493]; r2 [0.176, 0.200]

New vs returning students (selected model, test term): new students: n=355, mae 9.565, rmse 14.055, coverage 0.710; returning students: n=17702, mae 8.419, rmse 11.685, coverage 0.792

## 7. Limitations

- Public datasets differ from AURAK in population, delivery mode, grading and calendar; no AURAK data were used.
- GPA and letter-grade performance for AURAK can only be established with authorised AURAK records. The GPA head has no real-data validation; the letter-grade and mark heads were tested on real Universiti Malaya grades (SED, LMS data only), where the letter-grade head was weak (kappa 0.08-0.25) and only modestly better than the grade mix in log loss.
- Explanations describe the model's behaviour, not causes; correlations are not interventions.
- Thresholds, tiers and capacity defaults are provisional until set by the advising team.
- Score release lags are assumptions where the data have no release dates.