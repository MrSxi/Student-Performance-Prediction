# Data schema, adapters and features

## 1. Normalised internal schema

Every source is mapped into the same tables (pandas DataFrames; Parquet cache in `data/processed/<dataset>/`).
IDs are pseudonymous strings. `*` = unique key.

| Table | Columns | Notes |
|---|---|---|
| students | student_id*, admission_score (0-100, optional), entry_term_id | No names, emails, dates of birth or contact data. |
| terms | term_id*, term_order (int), label | `term_order` must increase in time. |
| offerings | offering_id* (course x term), course_id, term_id, credits, length_days, start_date, exam_start_day | `start_date` is only needed when other tables use dates instead of day offsets. `exam_start_day` = first day of the final-exam period (features stop the day before it). |
| enrollments | enrollment_id*, student_id, offering_id, registration_day, withdrawal_day, outcome_label, final_mark (0-100) + adapter context columns | `outcome_label`: a grade on the dataset's outcome scale, `W` (withdrawn), `X` (absent at first attempt, KU Leuven) or empty. |
| assessments | assessment_id*, offering_id, kind, due_day, weight, is_final_exam | Final exams are never model inputs. |
| assessment_results | enrollment_id + assessment_id*, submitted_day, score (0-100), is_banked, released_day | `released_day` (optional) = day the score became visible to advisors; without it, the dataset's marking lag is added to `submitted_day`. |
| activity | enrollment_id, day, channel (`lms` / `attendance`), subtype, value | Weekly aggregates are stored at the last day of the week, so windows never straddle a cut-off. |
| term_records | student_id + term_id*, term_gpa, credits | True GPA sources only (synthetic, institutional). |
| audit_attributes | student_id + protected attributes | Joined only by the fairness audit, never by the feature builder. |

### Time convention
* All times are **integer day offsets from the offering's first teaching day** (day 0). Pre-term days are negative.
* Teaching week *w* (w >= 1) covers days 7(w-1) to 7w-1. A checkpoint at week *k* has the inclusive cut-off **day 7k-1** ("end of week k"). Week 0's cut-off is day -1 (before classes).
* **Exam period.** Feature evidence for an offering stops at min(7k-1, exam_start_day - 1). With the AURAK-style calendar (15 teaching weeks, final exam in week 16) the week-16 checkpoint therefore uses evidence to the end of week 15: all coursework, nothing from the exam week (exam attendance or exam-week LMS use cannot leak the outcome). KU Leuven: Accountancy exams start in week 14, so its week-16 snapshot equals week 13. OULAD exams fall after week 16. The population (who is enrolled) still uses the nominal cut-off.
* **Score release.** An item counts as submitted when it is due and submitted by the cut-off, but its score counts only once released: `released_day` if recorded, else `submitted_day` + the marking lag for its kind (OULAD: computer-marked CMA 0 days, tutor-marked TMA 14 days, an assumption; sample and institutional data: `calendar.score_release_lag_days`, default 7, provisional). Without this, a checkpoint would use marks an advisor could not yet see.
* Sources with timestamps (KU Leuven) are converted to **local institution dates** first, then to offsets, which avoids time-zone ambiguity. An institutional extract may supply `*_date` columns (ISO dates). The loader converts them using `offerings.start_date` and reports malformed dates.

### Missing values
Numeric NaN means "unknown". Coursework averages are NaN when nothing was due yet. LMS and attendance features are NaN when the channel is not recorded or the checkpoint is week 0. Gradient-boosting models handle NaN natively. Columns that are entirely missing in training are dropped for that checkpoint.

Linear models (B1) use this preprocessing, fitted on training rows only:
* impute the training median and add a missing-indicator column;
* take `log1p` of LMS counts (not of percentiles, fractions or trends);
* standardise each column;
* clip standardised values to +/-10 training SDs;
* centre columns that are constant in training, but do not scale them.

The last two steps stop a value that never varied in training from saturating the model in a later term. In the KU Leuven case, course history does not exist in the first data year.

### Validation (`schema.validate_bundle`, `adapters/normalized_csv.load`, `batch.parse_and_validate`)
These checks raise clear errors:
* missing tables or columns, and empty files or tables
* non-numeric values and malformed dates
* duplicate keys and broken foreign keys
* scores outside 0-100
* unexpected outcome labels
* a letter scale that does not match the configured grading scale (incompatible grade scale)
* in batches: duplicate enrollment-checkpoint rows, checkpoints not in the model, and a `dataset_id` that differs from the loaded model (datasets are never mixed)

Messages contain counts, row numbers and column names, never identifiers or values.

## 2. Adapters and outcome mappings

| Dataset | Outcome scale (lowest first) | Risk event | GPA | Notes |
|---|---|---|---|---|
| synthetic (sample) | configured letter scale (F ... A) | F, or W after the checkpoint | true (synthetic) | Generated; withdrawals only up to the configured deadline (default end of week 8). |
| oulad (public) | **proxy** Fail < Pass < Distinction | Fail, or Withdrawn after the checkpoint | not supported | Plus a **coursework score proxy** (weighted TMA/CMA mean, unsubmitted = 0). Prior outcomes use a term lag of 2 because OU presentations overlap. |
| kuleuven (public) | **proxy** first-attempt grade bins Fail < Able to Push < Borderline < Pass < Excellent | not passed at the first attempt (grade < 10/20 or absent) | not supported | Student IDs namespaced by academic year **and course**. USER_ID numbers recur in both courses, but an ID's Accountancy and Global Economics results are uncorrelated (fail r = -0.005 to 0.056, grade r ~ 0.00), so they are not the same student and no cross-course prior is built. The build recomputes this check into the dataset notes. Exam periods come from `course_info.json`. |
| sed (public) | **real** Universiti Malaya letter grades F < D < D+ < C- < C < C+ < B- < B < B+ < A- < A < A+ (kind `external`: real, but another institution's scale) | final grade F (withdrawals excluded: no dates) | not supported | One semester (18 Feb - 29 Jun 2019). Final mark 0-100 is the mark target. Non-letter outcomes (P, S, U, CN, I, R, missing) and withdrawals are excluded and counted in the notes. Timestamps are UTC and converted to Malaysia time; grading events are dropped. Faculty is a course-level categorical feature. |
| institutional | configured letter scale | F, or W after the checkpoint (up to the deadline) | true, if `term_records.csv` is supplied | Disabled until an approval is recorded in settings. |

Term-forward splits (train -> calibration/selection -> held-out test):

| Dataset | Train | Calibration | Test |
|---|---|---|---|
| synthetic | SYN-T1 ... SYN-T6 | SYN-T7 | SYN-T8 |
| oulad | 2013B, 2013J | 2014B | 2014J |
| kuleuven | 2018-19 (both semesters) | 2019-20 (both semesters) | 2020-21 (both semesters) |
| sed | 1,387 courses (60% of enrollments) | 512 courses (20%) | 443 courses (20%) |

KU Leuven uses whole academic years. Semester 1 has only Accountancy and semester 2 only Global Economics, so a single-semester calibration term would contain one course only.

SED has one semester, so there is no later term to test on. Whole **courses** are held out instead: within each faculty, courses are shuffled (fixed seed) and assigned to training, calibration and test until each part holds its share of that faculty's enrollments. Students take courses in several parts at once; their outcomes in other courses are never features. Test results are also reported separately for students who take no training or calibration course (355 of 18,057 test-course enrollments, 2%). Course identity (`course_id`) is not a feature under this split, because every test course is unseen; faculty is.

SED calendar (inferred from the activity log, consistent with UM's "14 weeks of classes and 3 weeks for the exams"): day 0 = Monday 18 Feb 2019; mid-semester break in week 9 (15-21 Apr, activity halves); teaching ends 2 Jun; holiday week 3-9 Jun (Hari Raya Aidilfitri); final exams 10-29 Jun, so `exam_start_day` = 112.

Outcome kinds: `true` = real outcome on the configured (AURAK) scale; `external` = real outcome on another institution's scale (SED); `proxy` = a stand-in (OULAD, KU Leuven); `unsupported`.

## 3. Features by checkpoint

| Group | Examples | W0 | W4-W16 | Rule |
|---|---|---|---|---|
| Prior record | prior_cgpa, prior_fail_rate, prior_grade_frac, prior_n_courses | yes | yes | Only terms whose results were available before this term started. |
| Admission / registration context | admission_score, registration_day, prior_attempts, highest_education_level, studied_credits | yes | yes | Known at registration. |
| Course history | course_hist_event_rate, course_hist_grade_frac (smoothed) | yes | yes | Earlier terms only; never the current term. |
| Coursework to date | cw_frac_assessed, cw_n_due, cw_n_missing, cw_n_pending, cw_score_mean, cw_score_on_due, cw_score_min, cw_score_last, cw_lateness_mean | - | yes | An item counts as submitted if **due and submitted on or before the cut-off**; its score only once **released** by the cut-off. Pending items (submitted, not yet marked) are left out of the score averages; missing items count as 0 in `cw_score_on_due`. Final exams are always excluded. |
| Attendance | att_rate, att_rate_last2w | - | yes | Sessions up to the cut-off. |
| LMS | lms_total, lms_last2w, lms_per_week, lms_trend, lms_active_week_frac, lms_active_days, lms_<type> | (pre-term only if enabled) | yes | Activity on or before the cut-off. |
| LMS relative to classmates | lms_total_pct, lms_last2w_pct | - | yes | Percentile rank (0-1) within the same offering at the same cut-off. This removes term-wide shifts in LMS volume, such as the online 2020-21 KU Leuven year. |
| Elapsed / load | elapsed_frac, term_load, n_cw_items_total, credits | yes | yes | |
| Weekly patterns (optional set) | lms_last1w, lms_days_since_active, lms_inactive_weeks_end, lms_week_slope, lms_week_cv, lms_total_rel, lms_last1w_pct, cw_frac_late, cw_days_since_submit, cw_score_on_due_pct | - | if kept | Same cut-off rules. Days since activity is measured to the end of the last active week where only weekly totals are stored (OULAD). Each head is fitted with and without this set, and the set is kept only if it beats the standard features by the selection margin on the calibration term. |

**Never inputs:**
* final exam scores, final grades or marks, and outcome labels
* any record after the cut-off, including later withdrawals or registration changes
* same-term probation or standing, and grade changes
* aggregates over current or future terms
* protected attributes (used for the audit only)

`tests/test_features_leakage.py` injects future rows, late submissions, early scores for items not yet due, changed final exams and changed current or future outcomes. It asserts that earlier checkpoint features and predictions do not change.

Student-term rows for the GPA heads are credit-weighted means of the enrollment snapshot, plus courses withdrawn by the cut-off.

## 4. Labels

| Label | Definition | Population at checkpoint k |
|---|---|---|
| risk_fw | fail (or absent-fail) or withdrawal after the cut-off | enrolled at the cut-off (registered on or before it, not withdrawn by it) |
| letter | ordinal grade index on the dataset's outcome scale | graded enrollments only (withdrawn or absent excluded) |
| term_gpa | term GPA from term_records | student-terms with at least one enrollment in the population |
| risk_gpa | term_gpa below the configured threshold (default 2.0) | as term_gpa |
| score_proxy | OULAD final weighted coursework score | non-withdrawn OULAD enrollments in modules with coursework weight |

Withdrawal deadline: the configured AURAK deadline is the **end of week 8**, reported by the user on 8 Oct 2026 and still to be confirmed with the Registrar. From the week-8 checkpoint on, the risk event is therefore a final F only. Where a dataset declares a deadline, a withdrawal recorded after it is left **unlabelled** for the risk head (counted in the evaluation as "late withdrawals unlabelled") rather than counted as an event the tool says cannot happen. The service states the event with the deadline the model was trained with and warns if the setting has changed since. Public datasets keep their own rules (OU has no week-8 deadline; KU Leuven has no withdrawal data).

Letter-grade probabilities are conditional on completing the course. Wherever a withdrawal is still possible after the checkpoint, the output says so; the withdrawal risk is in the at-risk score.

## 5. Calibration safeguards

Risk probabilities from B1 and C1 are recalibrated on the calibration term, and every fitted calibrator is checked:

| Method setting | Rule |
|---|---|
| auto | isotonic when the calibration term has at least 200 events and 200 non-events; otherwise Platt (sigmoid) |
| isotonic | needs at least 10 distinct output levels. If it collapses to fewer, Platt is fitted instead. |
| Platt | the fitted slope must be positive. If not, the model is left uncalibrated and flagged. |

Each check's outcome appears in two places:
* "Calibration checks" on the Model evaluation page;
* the model card.

Grade probabilities from B1 and C1 are temperature-scaled on the calibration term: each probability p_j becomes p_j^(1/T), renormalised, with one temperature T per model chosen to minimise calibration-term log loss (T > 1 softens overconfident probabilities and lifts grades a model had put at zero). The most likely grade never changes, so kappa, accuracy and the confusion matrix are unaffected; log loss and Brier change. A temperature is kept only if it lowers the calibration log loss. B0 (the grade mix) is the reference and is not rescaled. Added 21 Oct 2026, after SED showed C1's grade probabilities to be worse than the grade mix on unseen courses.

## 6. Model selection

A model qualifies on the calibration term only if it shows skill there:

| Head | Qualifies when |
|---|---|
| risk | ROC-AUC above 0.5 and PR-AUC above the base rate; B1 and C1 also need an accepted calibrator |
| letter / ordinal | quadratic weighted kappa above 0; B1 and C1 also need a calibrated log loss below that of B0, the baseline grade mix |
| GPA / score | MAE below that of predicting the training-term mean |

Among qualifying models, C1 must beat the simpler qualifying models by the margin (PR-AUC or kappa +0.01, MAE 1% lower), then B1 must beat a qualifying B0. Risk heads then try E1 (average of the calibrated B1 and C1) and E2 (average of the calibrated B1, C1 and a random forest, 300 trees, minimum leaf 5, balanced class weights, calibrated like the others). Each replaces the current choice only if it beats it by the margin. An ensemble needs every member to have an accepted calibrator, and its explanations average the B1 and C1 contributions (the forest's share is not broken down). For grades, one summary rule per dataset (argmax, median or rounded expected grade) is chosen on the calibration term (mean QWK of B1 and C1 over all checkpoints) and kept only if it beats argmax by the margin. It is used for QWK, exact and within-one accuracy, the confusion matrix, grade model selection and the predicted grade shown. The probabilities are not changed. If no model qualifies, the head is marked **no demonstrated skill**: the service returns status `no_signal` with a labelled baseline (historical rate or course grade mix), never an individual prediction, and the dashboard withholds tiers at that checkpoint. A head whose training terms lack at least 5 events and 5 non-events (or too few graded rows) is not trained; the evaluation lists it under "not trained" with the reason, and the service returns `no_model`.
