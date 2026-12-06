# Research decision memo: student prediction tool (weeks 0, 4, 8, 12, 16)

**Date:** 8 October 2026
**Scope:** Recommend a dataset strategy and model approach for a tool that predicts, at weeks 0, 4, 8, 12 and 16, a student's final GPA (with an interval), final letter grade (ordered probabilities) and an at-risk score (calibrated probability).
**Companion files:** `Student_Prediction_Tool_Evidence_and_Recommendations.pptx` (deck), `Evidence_Ledger.xlsx` (claim-to-source trail; claim IDs below refer to its *Claims* sheet), `Coverage_and_Limitations.md`.

Labels used below: **Evidence** = supported by a folder file or verified online source; **Recommendation** = our proposal; **Inference** = our reading across sources.

---

## 1. Decision in one paragraph

No public dataset we could verify contains GPA, letter-grade and risk labels together with week-by-week history (Inference, C01). We therefore recommend two tracks. On public data, build and validate the checkpoint pipeline: **OULAD** is the primary development set, with **SED (Universiti Malaya)** and the **KU Leuven** dataset as external checks. In parallel, secure ethics approval and AURAK's own SIS, LMS, attendance and gradebook history, because the GPA model can only be trained and validated there. The model is one set of **gradient-boosted tree models per checkpoint** (CatBoost or LightGBM) with three task-specific heads. It must beat explicit baselines on a **student-grouped, term-forward** test, with every metric reported per checkpoint (Recommendation).

## 2. Recommended datasets

| Role | Dataset | Why (Evidence) | Main limitation |
|---|---|---|---|
| Primary development | **OULAD**, Open University, UK ([W1](https://doi.org/10.1038/sdata.2017.171), [W2](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset)) | 32,593 students in 22 module-presentations from 2013-14. Daily VLE click summaries, assessment dates and scores, registration and withdrawal days, and demographics. CC BY 4.0, open download (C34). Final result is Distinction / Pass / Fail / Withdrawn ([W3](https://rdrr.io/github/jakubkuzilek/oulad/man/student.html), C35). | No GPA or letter grade. Distance learners. Exam scores mostly missing. Presentations last about 9 months, so weeks 0-16 cover only the early part. |
| External check 1 | **SED**, Universiti Malaya ([W4](https://doi.org/10.1109/ACCESS.2025.3531102), [W5](https://github.com/shahreeza-kassim/SED)) | 16,609 students and 2,407 courses. Final mark (0-100) and letter grade for each of 90,089 student-course rows. Timestamped Moodle log with 12.1M rows (C36). The only open set we found with marks, letter grades and timestamped LMS logs at campus scale. | One semester, so no term-forward test. No demographics or prior GPA. The log is hosted on Google Drive. |
| External check 2 | **KU Leuven** ALPACAS dataset ([W6](https://doi.org/10.1038/s41597-026-06821-3), [W7](https://doi.org/10.5281/zenodo.17087849)) | Two first-year blended courses over three cohorts (2018-21), about 5,400 enrolments. Timestamped clicks and forum activity. Exam grade in 5 ordered bins, plus pass flags (C37). Supports a forward test that includes a COVID-year shift. | Grades are binned. No demographics. Two courses only. |
| Optional | **UCI Dropout and Academic Success** ([W9](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success)) | 4,424 students with enrolment data and semester grade averages (0-20) (C38). | No within-term data. |
| Literature reproduction only | **UCI Student Performance** ([W10](https://archive.ics.uci.edu/dataset/320/student+performance)) | The dataset most reused in the folder. G1, G2 and G3 on a 0-20 scale (C39). | Small sample. G3 tracks G1 and G2 closely, so it is useful for demonstrating leakage. |

**Screened out:** xAPI-Edu-Data (480 students, no timestamps), EdNet and ASSISTments (question-level correctness, no course grades), HarvardX person-course (a grade but no time series), Kaggle "Students Performance" (its GPA is synthetic by the author's own statement), and Oman SIS + Moodle + eDify (326 records, aggregated features) (C40).

**Feasibility gap (stated plainly):** public data can validate the pipeline, the risk head and the ordinal letter-grade head. It cannot validate a GPA model with weekly history. The OULAD coursework score and the SED final mark are course-level proxies, not GPA.

## 3. Recommended model approach (Recommendation)

- **Snapshot design.** For each (student, course, term, checkpoint), compute features only from records time-stamped on or before the checkpoint date. Week 0 is a baseline prior built from prior records, admissions data and course history. Week 16 uses all coursework but excludes the final exam (AURAK's example syllabus has 15 teaching weeks and the final exam in week 16, [W17](https://aurak.ac.ae/files/aurak/provost-page/AS%20and%20Business%20Undergraduate%20Syllabus%20-%20Example.pdf)).
- **Heads:**
  - *GPA:* gradient-boosted quantile regression (10th, 50th and 90th percentiles) with conformalized quantile regression ([W23](https://arxiv.org/abs/1905.03222)), giving a median and an 80% interval.
  - *Letter grade:* an ordinal model, either cumulative binary GBDTs ([W22](https://doi.org/10.1007/3-540-44795-4_13)) or a proportional-odds logistic baseline. It outputs probabilities over AURAK's 11 grades, with a 5-band fallback for sparse courses.
  - *Risk:* a GBDT with class weights and isotonic or Platt calibration fitted on a later term ([W24](https://doi.org/10.1145/1102351.1102430)). It outputs P(F or withdrawal) and tiers cut at advising capacity.
- **Staged comparison:** B0 rule baselines (prior CGPA; current coursework average below 60%, the F range), then B1 transparent models (elastic net, proportional-odds and L2 logistic), then C1 GBDT. A C2 sequence model is considered only with large, dense LMS logs and a clear gain over C1.
- **Checkpoint strategy:** start with a separate model per checkpoint, because each model then sees exactly the information available at that week and is easy to audit. In stage 2, compare one shared model with week as a feature. Defer sequence models.
- **Why trees first:** the features are tabular and mixed-type. Tree ensembles still outperform deep nets on typical tabular data ([W19](https://arxiv.org/abs/2207.08815), C41). In higher-education prediction, the simplest and most complex models performed similarly ([W20](https://doi.org/10.1177/23328584211037630), C42). This differs from paper-9, which recommends more deep learning (C49).

## 4. Evaluation design (Recommendation)

- Split by student (GroupKFold) inside training. Use term-forward train / tune / test, and also hold out whole courses. Public-data protocol: OULAD 2013 → 2014; KU Leuven 2018-20 → 2020-21; SED with held-out courses.
- Leakage controls: as-of joins; no target-derived inputs (final exam, final grade, later withdrawals, same-term probation, grade changes); fit all preprocessing and resampling inside folds; compute course statistics from earlier terms only ([W29](https://doi.org/10.1016/j.patter.2023.100804)).
- Metrics per checkpoint, with 95% bootstrap CIs and B0/B1 shown alongside:
  - *GPA:* MAE, RMSE, interval coverage and width.
  - *Letter grade:* quadratic weighted kappa, macro-F1, within-one-grade accuracy, multiclass Brier score.
  - *Risk:* PR-AUC, recall and precision at advising capacity, Brier score, calibration slope and intercept, decision-curve net benefit ([W25](https://doi.org/10.1177/0272989X06295361)).
- Fairness: slice recall, false-positive rate, calibration and ABROCA by subgroup ([W26](https://doi.org/10.1145/3303772.3303791)). Use protected attributes for auditing, not as default inputs; in a 93,457-student study, including them barely changed performance ([W27](https://doi.org/10.1145/3430895.3460139)).
- Report using the TRIPOD+AI structure ([W30](https://doi.org/10.1136/bmj-2023-078378)). The tool is advisory only, an advisor reviews every flag, and it is never used for admission, grading or discipline.

## 5. Key trade-offs

| Choice | Gain | Cost |
|---|---|---|
| Separate model per checkpoint vs a shared model | Clean feature availability; easy audit | Less data per model; trajectories across weeks may be less smooth |
| GBDT vs linear/ordinal models | Usually captures interactions and non-linearity | Needs calibration and explanation layers; gain over B1 must be shown, not assumed |
| Ordinal head vs plain multiclass | Respects grade order; better near-miss behaviour | Slightly more complex to implement and explain |
| Public-first prototype vs waiting for AURAK data | Pipeline and leakage tests ready early | Public populations (UK distance learners, Malaysian and Belgian campuses) differ from AURAK |
| Excluding protected attributes as inputs | Lower discrimination risk; simpler governance | Possible small loss in fairness calibration; still needs auditing |

## 6. Assumptions

1. "Final GPA" means the end-of-term semester GPA on AURAK's 4.0 scale. Projected CGPA is derived from it.
2. AURAK's grading scale is as published in the Fall 2018 example syllabus (A = 95-100 = 4.0 … F = 0-59 = 0), and good standing requires CGPA ≥ 2.0 (Student Handbook 2016-17, p.50). Both may have changed.
3. The AURAK semester has about 15 teaching weeks plus a final-exam week. The mid-term grade report and the withdrawal deadline fall between weeks 4 and 12.
4. AURAK's SIS, LMS, attendance and gradebook systems can export time-stamped records. This is not yet confirmed.
5. "At least 3 years" of terms is a planning assumption, not a sample-size calculation.

## 7. Unresolved questions

1. Term GPA or CGPA as the "final GPA" target?
2. Which LMS and attendance systems does AURAK use, and do their exports carry timestamps and assessment due dates?
3. Who acts on a risk flag, and what is weekly advising capacity? This sets the tier thresholds.
4. Which subgroups may lawfully be audited (for example nationality or disability), and under what ethics approval?
5. Are there enough enrolments per course for course-level letter-grade models, or must the model pool across courses with course features?
6. SED: confirm the semester start date (needed for week indexing) and the stability of the Google Drive log link. KU Leuven: confirm that student IDs link the two courses.

## 8. Immediate next steps

1. Fix the SLR draft: citation numbering ([139], [197] and others versus a 33-item list), the retracted paper-23, paper-20's dataset claim, the reference 15 author mismatch, and the empty Sections 4-7.
2. Download OULAD and write the as-of snapshot builder and leakage tests.
3. Request AURAK's data dictionary from the Registrar and IT, and draft the ethics submission.
4. Pre-register the splits, metrics and baselines (TRIPOD+AI checklist) before looking at AURAK test terms.
