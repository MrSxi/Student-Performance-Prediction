# Model card: oulad (oulad-20261028T060005Z)

> **PUBLIC-DATA DEMONSTRATION.** Trained on a public dataset whose outcomes are not AURAK GPA or letter grades. Results do not establish how a model would perform on AURAK students.

> **DEVELOPMENT TEST.** DEVELOPMENT TEST: the held-out test term was inspected while the method was being built (design changes were made after looking at test-term behaviour), so these test metrics are optimistic. A confirmatory result needs a frozen method scored once on data nobody has inspected.

## 1. Intended use (TRIPOD+AI: title, objectives)
Advisory early-warning support at fixed term checkpoints. Every flag must be reviewed by a human advisor before any outreach. Not for admission, grading, discipline or any automated decision.

## 2. Data source and participants

- Dataset: oulad (OULAD 2017 release (UCI id 349)); mode: public
- Provenance: Open University (UK) Learning Analytics Dataset, 2013-2014 presentations, distance learning.
- Licence: CC BY 4.0 (Kuzilek, Hlosta & Zdrahal 2017). Raw data stay in data/raw and are not redistributed.
- Split (term-forward): train terms 2013B, 2013J; calibration/selection term(s) 2014B; held-out test term(s) 2014J. Students may appear in more than one term; their earlier-term records are past information. Test results are also reported separately for new and returning students.
- Note: Dropped 45 enrollments with no registration date (cannot place them at a checkpoint).
- Note: Dropped 93 'Withdrawn' enrollments with no unregistration date (withdrawal timing unknown).
- Note: Ignored unregistration dates on 9 enrollments whose final_result is not Withdrawn.
- Note: Coursework score proxy undefined (all coursework weight 0) for: GGG_2013J, GGG_2014B, GGG_2014J
- Note: 11 assessment(s) without a date were placed at the end of the presentation (dataset documentation: final exams take place in the last week).
- Note: Public-data demonstration: OULAD outcomes are not AURAK GPA or letter grades.

## 3. Outcomes

| Target | Support | Definition / reason |
|---|---|---|
| term_gpa | not supported | OULAD has no GPA or grade points; not supported by this dataset. |
| letter | proxy | PROXY: OULAD final_result on the ordered scale Fail < Pass < Distinction, conditional on the student not withdrawing. Not a letter grade. |
| risk_fw | true | final_result Fail, or Withdrawn with an unregistration date after the checkpoint cut-off. |
| risk_gpa | not supported | OULAD has no GPA; not supported by this dataset. |
| score_proxy | proxy | PROXY: final weighted coursework score (TMA/CMA, 0-100, unsubmitted = 0). Not a GPA and excludes the exam. |

Risk event at training: final_result Fail, or Withdrawn with an unregistration date after the checkpoint cut-off.

## 4. Predictors and timing
Checkpoints: weeks [0, 4, 8, 12, 16]; cut-off = end of week k (day 7k-1), but never inside an offering's final-exam period (features stop the day before it). Coursework scores count only once released (release lags by assessment kind: {'CMA': 0.0, 'TMA': 14.0}). Withdrawal deadline setting: week 8 (user_reported_unconfirmed). Dataset note: OU presentations run about 9 months (234-269 days). Checkpoint weeks are absolute weeks from the presentation start, so W16 covers roughly the first 40% of a presentation. Tutor-marked (TMA) scores become visible 14 days after submission (assumed marking turnaround); computer-marked (CMA) scores immediately.

Protected attributes are used only for the subgroup audit, never as inputs. Missing values: trees use them natively; linear models use training medians plus missing-value indicators.

## 5. Analysis

- Ladder per checkpoint and head: B0 explicit baseline, B1 interpretable model, C1 gradient boosting (lightgbm, with monotone constraints). Selection on the calibration term only. A model qualifies only if it shows skill there (risk: ROC-AUC above 0.5, PR-AUC above the base rate and an accepted calibrator; grades: QWK above 0; regression: lower MAE than the training mean). Among qualifying models C1 must beat the simpler ones by a margin, then B1 must beat B0. Risk heads then try E1 (average of the calibrated B1 and C1 probabilities) and E2 (average of the calibrated B1, C1 and a random forest); each replaces the current choice only if it beats it by the margin. If none qualifies, B0 is kept, flagged 'no demonstrated skill', and individual predictions are withheld.
- Feature sets: from week 1, each head is also fitted with richer weekly features (click patterns, days since last activity, late submissions, standing among classmates). They are kept only if they beat the standard features by the same margin on the calibration term.
- Intervals: split-conformal (B0/B1) or conformalized quantile regression (C1) on the calibration term.
- Risk probabilities: class weights in training, then Platt/isotonic recalibration on the calibration term. Isotonic needs at least 10 distinct levels (else Platt); Platt needs a positive slope (else left uncalibrated).
- Predicted grade (one grade from the probabilities): **argmax**, chosen once for the dataset on the calibration term (mean calibration QWK of B1 and C1: argmax 0.396, median 0.382, expected 0.364); a rule other than argmax is used only if it beats argmax by the margin. QWK, exact and within-one accuracy, the confusion matrix and grade model selection use this rule.
- Grade probabilities (B1, C1): temperature scaling on the calibration term (one parameter, fitted on log loss). A learned grade model qualifies only if its QWK is above 0 and its calibrated log loss beats the baseline grade mix (B0).
- 95% intervals: student-cluster bootstrap on the test term; the selected risk model has intervals for every reported metric. Capacity metrics apply the advisor capacity within each term, as the dashboard does.

## 6. Results on the held-out test term (per checkpoint)

### Week 0 (cut-off day -1; population {'train': 12486, 'calibration': 6951, 'test': 10143})

**At-risk (fail or withdrawal after the checkpoint)** - selected **B1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat B1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) did not beat B1 by the margin on pr_auc; c1 did not beat the simpler qualifying models by the margin on pr_auc; B0 did not qualify.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 10143 | 0.469 | 0.500 | 0.249 | nan | 0.365 | 0.078 |
| B1 | 10143 | 0.576 | 0.625 | 0.240 | 1.146 | 0.682 | 0.145 |
| C1 | 10143 | 0.566 | 0.616 | 0.240 | 0.582 | 0.663 | 0.141 |
| E1 | 10143 | 0.586 | 0.626 | 0.239 | 1.249 | 0.671 | 0.143 |
| E2 | 10143 | 0.589 | 0.627 | 0.239 | 1.386 | 0.667 | 0.142 |

95% intervals for the selected model: pr_auc [0.559, 0.589]; roc_auc [0.615, 0.635]; brier [0.238, 0.242]; calibration_intercept [-0.231, -0.158]; calibration_slope [1.013, 1.251]; precision_at_capacity [0.651, 0.710]; recall_at_capacity [0.139, 0.151]; net_benefit_at_threshold [0.280, 0.305]

New vs returning students (selected model, test term): new students: n=8629, events 3858, base_rate 0.447, pr_auc 0.547, roc_auc 0.621, brier 0.241, calibration_slope 1.131; returning students: n=1514, events 904, base_rate 0.597, pr_auc 0.693, roc_auc 0.628, brier 0.232, calibration_slope 1.026

Calibration checks: B1: isotonic (27 levels); C1: isotonic (18 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (22 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on qwk.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 7328 | 0.000 | 0.244 | 1.000 | 0.574 |
| B1 | 7328 | 0.075 | 0.294 | 0.998 | 0.566 |
| C1 | 7328 | 0.101 | 0.314 | 0.995 | 0.560 |

95% intervals for the selected model: qwk [0.083, 0.116]; macro_f1 [0.305, 0.322]; within_one [0.993, 0.997]; brier [0.554, 0.568]; log_loss [0.925, 0.944]; accuracy [0.567, 0.592]

New vs returning students (selected model, test term): new students: n=6351, qwk 0.051, macro_f1 0.289, within_one 0.996; returning students: n=977, qwk 0.255, macro_f1 0.384, within_one 0.992

Calibration checks: B1: temperature 1.36 (calibration log loss 0.992 -> 0.980); C1: temperature 1.36 (calibration log loss 0.993 -> 0.981)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.081, log loss 0.980 vs grade mix 1.014; C1 qualifies: QWK 0.092, log loss 0.981 vs grade mix 1.014

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 6737 | 22.739 | 27.279 | 0.870 | 78.611 |
| B1 | 6737 | 21.694 | 26.832 | 0.875 | 78.114 |
| C1 | 6737 | 20.293 | 26.845 | 0.823 | 75.976 |

95% intervals for the selected model: mae [19.914, 20.693]; rmse [26.340, 27.305]; coverage [0.815, 0.832]; mean_width [75.745, 76.211]; r2 [0.024, 0.056]

New vs returning students (selected model, test term): new students: n=5765, mae 19.838, rmse 26.555, coverage 0.828; returning students: n=972, mae 22.990, rmse 28.504, coverage 0.792

**Subgroup audit, week 0** (audit only; Elevated cut-off 0.250; High tier = capacity-limited list)

| Attribute | Groups reported | Suppressed | Recall at cut-off (min-max) | Recall in High tier (min-max) | Max abs calibration gap | Max ABROCA |
|---|---|---|---|---|---|---|
| gender | 2 | 0 | 0.999-1.000 | 0.138-0.150 | 0.065 | 0.010 |
| age_band | 3 | 0 | 0.998-1.000 | 0.056-0.153 | 0.077 | 0.057 |
| disability | 2 | 0 | 1.000-1.000 | 0.136-0.218 | 0.055 | 0.017 |
| imd_band | 11 | 0 | 0.991-1.000 | 0.088-0.199 | 0.189 | 0.063 |

### Week 4 (cut-off day 27; population {'train': 11811, 'calibration': 6506, 'test': 9126})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E2**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) beat C1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E2: E1 (the average of the calibrated B1 and C1 probabilities) did not beat C1 by the margin on pr_auc; c1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on pr_auc.

Features: Standard features (E2) pr_auc 0.7818 vs with weekly patterns (E2) 0.7854 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 9126 | 0.402 | 0.500 | 0.242 | nan | 0.319 | 0.079 |
| B1 | 9126 | 0.663 | 0.743 | 0.198 | 0.986 | 0.807 | 0.201 |
| C1 | 9126 | 0.678 | 0.750 | 0.196 | 0.876 | 0.838 | 0.208 |
| E1 | 9126 | 0.686 | 0.752 | 0.194 | 1.007 | 0.829 | 0.206 |
| E2 | 9126 | 0.696 | 0.756 | 0.192 | 1.072 | 0.851 | 0.212 |

95% intervals for the selected model: pr_auc [0.680, 0.713]; roc_auc [0.746, 0.767]; brier [0.189, 0.196]; calibration_intercept [-0.121, -0.033]; calibration_slope [1.023, 1.132]; precision_at_capacity [0.828, 0.876]; recall_at_capacity [0.206, 0.219]; net_benefit_at_threshold [0.222, 0.247]

New vs returning students (selected model, test term): new students: n=7761, events 2919, base_rate 0.376, pr_auc 0.660, roc_auc 0.744, brier 0.192, calibration_slope 1.043; returning students: n=1365, events 752, base_rate 0.551, pr_auc 0.808, roc_auc 0.775, brier 0.193, calibration_slope 1.137

Calibration checks: B1: isotonic (37 levels); C1: isotonic (40 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (38 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on qwk.

Features: Standard features (B1) qwk 0.3524 vs with weekly patterns (C1) 0.3743 on the calibration term: weekly patterns kept, because they beat the standard set by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 7430 | 0.000 | 0.244 | 1.000 | 0.574 |
| B1 | 7430 | 0.306 | 0.414 | 0.991 | 0.531 |
| C1 | 7430 | 0.324 | 0.426 | 0.992 | 0.519 |

95% intervals for the selected model: qwk [0.303, 0.342]; macro_f1 [0.416, 0.435]; within_one [0.989, 0.994]; brier [0.511, 0.527]; log_loss [0.854, 0.878]; accuracy [0.609, 0.629]

New vs returning students (selected model, test term): new students: n=6447, qwk 0.291, macro_f1 0.413, within_one 0.993; returning students: n=983, qwk 0.416, macro_f1 0.460, within_one 0.985

Calibration checks: B1: temperature 1.57 (calibration log loss 0.931 -> 0.895); C1: temperature 1.30 (calibration log loss 0.879 -> 0.866)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.335, log loss 0.895 vs grade mix 1.014; C1 qualifies: QWK 0.374, log loss 0.866 vs grade mix 1.014

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 17.7985 vs with weekly patterns (C1) 17.8700 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 6807 | 22.130 | 28.415 | 0.823 | 64.439 |
| B1 | 6807 | 18.387 | 23.503 | 0.825 | 57.669 |
| C1 | 6807 | 17.616 | 23.272 | 0.779 | 55.512 |

95% intervals for the selected model: mae [17.273, 17.950]; rmse [22.820, 23.738]; coverage [0.768, 0.787]; mean_width [55.195, 55.789]; r2 [0.251, 0.304]

New vs returning students (selected model, test term): new students: n=5829, mae 17.201, rmse 22.945, coverage 0.783; returning students: n=978, mae 20.091, rmse 25.132, coverage 0.753

**Subgroup audit, week 4** (audit only; Elevated cut-off 0.250; High tier = capacity-limited list)

| Attribute | Groups reported | Suppressed | Recall at cut-off (min-max) | Recall in High tier (min-max) | Max abs calibration gap | Max ABROCA |
|---|---|---|---|---|---|---|
| gender | 2 | 0 | 0.869-0.929 | 0.169-0.240 | 0.016 | 0.070 |
| age_band | 3 | 0 | 0.742-0.922 | 0.129-0.230 | 0.037 | 0.049 |
| disability | 2 | 0 | 0.901-0.934 | 0.211-0.220 | 0.063 | 0.013 |
| imd_band | 11 | 0 | 0.865-0.929 | 0.144-0.242 | 0.098 | 0.033 |

**Course-transfer check, week 4**: C1 retrained without the held-out courses (same tuned settings; course_id not used), scored on those courses' test-term rows, vs the C1 model that saw them; before calibration. 'No history' also drops earlier-term statistics of the held-out courses, as for a brand-new course.

- 4 held-out courses, n=4071: PR-AUC unseen 0.689, unseen and no course history 0.689, seen 0.716; ROC-AUC unseen 0.744, no history 0.744, seen 0.771
- 3 held-out courses, n=5055: PR-AUC unseen 0.594, unseen and no course history 0.594, seen 0.670; ROC-AUC unseen 0.654, no history 0.654, seen 0.735

### Week 8 (cut-off day 55; population {'train': 11430, 'calibration': 6210, 'test': 8791})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat B1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 did not beat the simpler qualifying models by the margin on pr_auc; B1 beat B0 by the margin on pr_auc.

Features: Standard features (E1) pr_auc 0.8242 vs with weekly patterns (E1) 0.8244 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 8791 | 0.613 | 0.714 | 0.199 | 0.768 | 0.818 | 0.216 |
| B1 | 8791 | 0.715 | 0.777 | 0.178 | 0.788 | 0.915 | 0.241 |
| C1 | 8791 | 0.729 | 0.800 | 0.172 | 0.886 | 0.917 | 0.242 |
| E1 | 8791 | 0.742 | 0.797 | 0.171 | 0.946 | 0.928 | 0.245 |
| E2 | 8791 | 0.744 | 0.798 | 0.172 | 1.009 | 0.927 | 0.244 |

95% intervals for the selected model: pr_auc [0.729, 0.757]; roc_auc [0.787, 0.806]; brier [0.167, 0.175]; calibration_intercept [-0.153, -0.067]; calibration_slope [0.900, 0.995]; precision_at_capacity [0.911, 0.947]; recall_at_capacity [0.238, 0.252]; net_benefit_at_threshold [0.212, 0.236]

New vs returning students (selected model, test term): new students: n=7514, events 2671, base_rate 0.355, pr_auc 0.722, roc_auc 0.792, brier 0.169, calibration_slope 0.952; returning students: n=1277, events 664, base_rate 0.520, pr_auc 0.816, roc_auc 0.795, brier 0.186, calibration_slope 0.854

Calibration checks: B1: isotonic (42 levels); C1: isotonic (38 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (47 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **B1**: C1 did not beat the simpler qualifying models by the margin on qwk; B0 did not qualify.

Features: Standard features (B1) qwk 0.4701 vs with weekly patterns (B1) 0.4614 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 7431 | 0.000 | 0.244 | 1.000 | 0.574 |
| B1 | 7431 | 0.395 | 0.510 | 0.991 | 0.500 |
| C1 | 7431 | 0.405 | 0.498 | 0.992 | 0.475 |

95% intervals for the selected model: qwk [0.372, 0.416]; macro_f1 [0.498, 0.523]; within_one [0.989, 0.994]; brier [0.491, 0.509]; log_loss [0.814, 0.844]; accuracy [0.612, 0.633]

New vs returning students (selected model, test term): new students: n=6448, qwk 0.374, macro_f1 0.498, within_one 0.992; returning students: n=983, qwk 0.487, macro_f1 0.571, within_one 0.989

Calibration checks: B1: temperature 1.21 (calibration log loss 0.790 -> 0.783); C1: temperature 1.15 (calibration log loss 0.784 -> 0.780)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.470, log loss 0.783 vs grade mix 1.014; C1 qualifies: QWK 0.453, log loss 0.780 vs grade mix 1.014

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 13.1279 vs with weekly patterns (B1) 13.5145 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 6808 | 15.456 | 22.258 | 0.801 | 43.422 |
| B1 | 6808 | 15.426 | 19.807 | 0.728 | 39.999 |
| C1 | 6808 | 13.648 | 18.614 | 0.802 | 46.075 |

95% intervals for the selected model: mae [13.347, 13.886]; rmse [18.232, 18.962]; coverage [0.793, 0.811]; mean_width [45.617, 46.508]; r2 [0.516, 0.557]

New vs returning students (selected model, test term): new students: n=5830, mae 13.449, rmse 18.525, coverage 0.808; returning students: n=978, mae 14.839, rmse 19.135, coverage 0.767

**Subgroup audit, week 8** (audit only; Elevated cut-off 0.250; High tier = capacity-limited list)

| Attribute | Groups reported | Suppressed | Recall at cut-off (min-max) | Recall in High tier (min-max) | Max abs calibration gap | Max ABROCA |
|---|---|---|---|---|---|---|
| gender | 2 | 0 | 0.842-0.883 | 0.198-0.275 | 0.024 | 0.054 |
| age_band | 3 | 0 | 0.692-0.885 | 0.077-0.267 | 0.045 | 0.039 |
| disability | 2 | 0 | 0.863-0.893 | 0.243-0.254 | 0.030 | 0.011 |
| imd_band | 11 | 0 | 0.784-0.893 | 0.165-0.305 | 0.061 | 0.028 |

**Course-transfer check, week 8**: C1 retrained without the held-out courses (same tuned settings; course_id not used), scored on those courses' test-term rows, vs the C1 model that saw them; before calibration. 'No history' also drops earlier-term statistics of the held-out courses, as for a brand-new course.

- 4 held-out courses, n=3882: PR-AUC unseen 0.680, unseen and no course history 0.680, seen 0.733; ROC-AUC unseen 0.756, no history 0.756, seen 0.795
- 3 held-out courses, n=4909: PR-AUC unseen 0.709, unseen and no course history 0.709, seen 0.757; ROC-AUC unseen 0.765, no history 0.765, seen 0.803

### Week 12 (cut-off day 83; population {'train': 11135, 'calibration': 6019, 'test': 8483})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E1**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) did not beat E1 by the margin on pr_auc; e1 (the average of the calibrated B1 and C1 probabilities) beat C1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E1: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on pr_auc.

Features: Standard features (E1) pr_auc 0.8520 vs with weekly patterns (E1) 0.8602 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 8483 | 0.669 | 0.777 | 0.178 | 0.789 | 0.848 | 0.238 |
| B1 | 8483 | 0.735 | 0.803 | 0.163 | 1.118 | 0.952 | 0.267 |
| C1 | 8483 | 0.750 | 0.826 | 0.155 | 0.985 | 0.952 | 0.267 |
| E1 | 8483 | 0.768 | 0.824 | 0.154 | 1.196 | 0.962 | 0.270 |
| E2 | 8483 | 0.772 | 0.826 | 0.154 | 1.164 | 0.959 | 0.269 |

95% intervals for the selected model: pr_auc [0.755, 0.781]; roc_auc [0.814, 0.834]; brier [0.150, 0.159]; calibration_intercept [-0.015, 0.082]; calibration_slope [1.144, 1.260]; precision_at_capacity [0.945, 0.979]; recall_at_capacity [0.263, 0.277]; net_benefit_at_threshold [0.201, 0.224]

New vs returning students (selected model, test term): new students: n=7265, events 2422, base_rate 0.333, pr_auc 0.750, roc_auc 0.821, brier 0.151, calibration_slope 1.204; returning students: n=1218, events 605, base_rate 0.497, pr_auc 0.837, roc_auc 0.824, brier 0.177, calibration_slope 1.075

Calibration checks: B1: isotonic (33 levels); C1: isotonic (37 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (43 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on qwk.

Features: Standard features (C1) qwk 0.5367 vs with weekly patterns (B1) 0.5339 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 7432 | 0.000 | 0.244 | 1.000 | 0.574 |
| B1 | 7432 | 0.496 | 0.574 | 0.995 | 0.451 |
| C1 | 7432 | 0.477 | 0.543 | 0.995 | 0.440 |

95% intervals for the selected model: qwk [0.459, 0.492]; macro_f1 [0.529, 0.555]; within_one [0.993, 0.996]; brier [0.432, 0.450]; log_loss [0.719, 0.745]; accuracy [0.660, 0.682]

New vs returning students (selected model, test term): new students: n=6448, qwk 0.461, macro_f1 0.538, within_one 0.995; returning students: n=984, qwk 0.522, macro_f1 0.549, within_one 0.994

Calibration checks: B1: temperature 1.46 (calibration log loss 0.797 -> 0.768); C1: temperature 1.22 (calibration log loss 0.723 -> 0.714)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.519, log loss 0.768 vs grade mix 1.013; C1 qualifies: QWK 0.537, log loss 0.714 vs grade mix 1.013

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 10.5979 vs with weekly patterns (C1) 10.5643 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 6809 | 12.182 | 18.402 | 0.815 | 39.100 |
| B1 | 6809 | 11.590 | 15.641 | 0.796 | 34.449 |
| C1 | 6809 | 10.365 | 15.060 | 0.798 | 34.085 |

95% intervals for the selected model: mae [10.090, 10.657]; rmse [14.670, 15.494]; coverage [0.788, 0.806]; mean_width [33.745, 34.412]; r2 [0.680, 0.711]

New vs returning students (selected model, test term): new students: n=5830, mae 10.064, rmse 14.814, coverage 0.802; returning students: n=979, mae 12.160, rmse 16.445, coverage 0.778

**Subgroup audit, week 12** (audit only; Elevated cut-off 0.250; High tier = capacity-limited list)

| Attribute | Groups reported | Suppressed | Recall at cut-off (min-max) | Recall in High tier (min-max) | Max abs calibration gap | Max ABROCA |
|---|---|---|---|---|---|---|
| gender | 2 | 0 | 0.821-0.848 | 0.250-0.283 | 0.026 | 0.043 |
| age_band | 3 | 0 | 0.750-0.855 | 0.125-0.285 | 0.053 | 0.047 |
| disability | 2 | 0 | 0.826-0.880 | 0.267-0.288 | 0.047 | 0.015 |
| imd_band | 11 | 0 | 0.711-0.884 | 0.167-0.325 | 0.035 | 0.033 |

### Week 16 (cut-off day 111; population {'train': 10781, 'calibration': 5834, 'test': 8232})

**At-risk (fail or withdrawal after the checkpoint)** - selected **E2**: E2 (the average of the calibrated B1, C1 and random-forest probabilities) beat C1, the model that would otherwise be used, by at least the margin on pr_auc on the calibration term. Without E2: E1 (the average of the calibrated B1 and C1 probabilities) did not beat C1 by the margin on pr_auc; c1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on pr_auc.

Features: Standard features (E2) pr_auc 0.8737 vs with weekly patterns (E2) 0.8786 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | pr_auc | roc_auc | brier | calibration_slope | precision_at_capacity | recall_at_capacity |
|---|---|---|---|---|---|---|---|
| B0 | 8232 | 0.684 | 0.808 | 0.174 | 0.639 | 0.868 | 0.257 |
| B1 | 8232 | 0.748 | 0.831 | 0.152 | 0.839 | 0.933 | 0.277 |
| C1 | 8232 | 0.766 | 0.847 | 0.144 | 0.837 | 0.949 | 0.281 |
| E1 | 8232 | 0.778 | 0.845 | 0.145 | 0.928 | 0.945 | 0.280 |
| E2 | 8232 | 0.785 | 0.848 | 0.143 | 0.966 | 0.947 | 0.281 |

95% intervals for the selected model: pr_auc [0.772, 0.799]; roc_auc [0.838, 0.857]; brier [0.139, 0.147]; calibration_intercept [-0.367, -0.245]; calibration_slope [0.920, 1.009]; precision_at_capacity [0.932, 0.961]; recall_at_capacity [0.272, 0.290]; net_benefit_at_threshold [0.195, 0.218]

New vs returning students (selected model, test term): new students: n=7084, events 2241, base_rate 0.316, pr_auc 0.770, roc_auc 0.845, brier 0.140, calibration_slope 0.961; returning students: n=1148, events 535, base_rate 0.466, pr_auc 0.844, roc_auc 0.844, brier 0.160, calibration_slope 0.947

Calibration checks: B1: isotonic (40 levels); C1: isotonic (44 levels); E1: average of the calibrated B1 and C1 probabilities; RF: isotonic (35 levels); E2: average of the calibrated B1, C1 and random-forest probabilities

**Letter grade / ordinal outcome** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on qwk.

Features: Standard features (C1) qwk 0.5483 vs with weekly patterns (C1) 0.5645 on the calibration term: weekly patterns kept, because they beat the standard set by the margin.

| Model | n | qwk | macro_f1 | within_one | brier |
|---|---|---|---|---|---|
| B0 | 7433 | 0.000 | 0.244 | 1.000 | 0.574 |
| B1 | 7433 | 0.486 | 0.545 | 0.991 | 0.430 |
| C1 | 7433 | 0.461 | 0.536 | 0.987 | 0.436 |

95% intervals for the selected model: qwk [0.439, 0.481]; macro_f1 [0.523, 0.549]; within_one [0.984, 0.989]; brier [0.425, 0.447]; log_loss [0.708, 0.744]; accuracy [0.663, 0.687]

New vs returning students (selected model, test term): new students: n=6448, qwk 0.457, macro_f1 0.538, within_one 0.988; returning students: n=985, qwk 0.438, macro_f1 0.503, within_one 0.981

Calibration checks: B1: temperature 1.30 (calibration log loss 0.702 -> 0.686); C1: temperature 1.21 (calibration log loss 0.674 -> 0.666)

Qualification on the calibration term: B0 does not qualify: QWK 0.000 is not above 0; B1 qualifies: QWK 0.533, log loss 0.686 vs grade mix 1.013; C1 qualifies: QWK 0.564, log loss 0.666 vs grade mix 1.013

**Coursework score proxy** - selected **C1**: C1 showed skill and beat the simpler qualifying models on the calibration term by at least the margin on mae.

Features: Standard features (C1) mae 7.5287 vs with weekly patterns (C1) 7.5797 on the calibration term: standard features kept, because the weekly patterns did not beat them by the margin.

| Model | n | mae | rmse | coverage | mean_width |
|---|---|---|---|---|---|
| B0 | 6810 | 10.353 | 15.887 | 0.807 | 31.409 |
| B1 | 6810 | 10.883 | 15.374 | 0.682 | 23.969 |
| C1 | 6810 | 9.502 | 14.284 | 0.729 | 25.737 |

95% intervals for the selected model: mae [9.238, 9.715]; rmse [13.897, 14.674]; coverage [0.719, 0.738]; mean_width [25.431, 26.019]; r2 [0.710, 0.747]

New vs returning students (selected model, test term): new students: n=5830, mae 9.378, rmse 14.227, coverage 0.724; returning students: n=980, mae 10.235, rmse 14.623, coverage 0.756

**Subgroup audit, week 16** (audit only; Elevated cut-off 0.250; High tier = capacity-limited list)

| Attribute | Groups reported | Suppressed | Recall at cut-off (min-max) | Recall in High tier (min-max) | Max abs calibration gap | Max ABROCA |
|---|---|---|---|---|---|---|
| gender | 2 | 0 | 0.845-0.877 | 0.275-0.289 | 0.077 | 0.026 |
| age_band | 3 | 0 | 0.739-0.871 | 0.217-0.300 | 0.045 | 0.032 |
| disability | 2 | 0 | 0.847-0.940 | 0.253-0.284 | 0.046 | 0.026 |
| imd_band | 11 | 0 | 0.791-0.887 | 0.203-0.333 | 0.067 | 0.033 |

## 7. Limitations

- Public datasets differ from AURAK in population, delivery mode, grading and calendar; no AURAK data were used.
- GPA and letter-grade performance for AURAK can only be established with authorised AURAK records. The GPA head has no real-data validation; the letter-grade and mark heads were tested on real Universiti Malaya grades (SED, LMS data only), where the letter-grade head was weak (kappa 0.08-0.25) and only modestly better than the grade mix in log loss.
- Explanations describe the model's behaviour, not causes; correlations are not interventions.
- Thresholds, tiers and capacity defaults are provisional until set by the advising team.
- Score release lags are assumptions where the data have no release dates.