# After the research-driven experiments (current models)

Generated from the LATEST artifact of each dataset. Test numbers are on the held-out test term (or test courses for SED), selected model, with 95% student-cluster bootstrap intervals. These test terms were inspected during development, so they are a **development test**, not an untouched test. SYNTHETIC rows check the pipeline only.


## oulad (`oulad-20261028T060005Z`)

Split: train terms 2013B, 2013J; calibration/selection term(s) 2014B; held-out test term(s) 2014J. Seed 42, backend lightgbm, monotone constraints True, score release lags {'CMA': 0.0, 'TMA': 14.0}.

Not supported by this dataset (no metric is produced): term_gpa (OULAD has no GPA or grade points; not supported by this dataset.); risk_gpa (OULAD has no GPA; not supported by this dataset.)

| Week | Target | Selected | Features | Primary [95% CI] | Other test metrics |
|---|---|---|---|---|---|
| 0 | risk_fw | B1 | standard | PR-AUC 0.576 [0.559, 0.589]; ROC-AUC 0.625 [0.615, 0.635] | base rate 0.469; Brier 0.240; log loss 0.673; cal. slope 1.15; ECE 0.048; precision/recall at capacity 0.68/0.15 |
| 0 | letter | C1 | standard | QWK 0.101 [0.083, 0.116] | exact 0.579; within one 0.995; log loss 0.934 (grade mix 0.968); macro-F1 0.314 |
| 0 | score_proxy | C1 | standard | MAE 20.293 [19.914, 20.693] | RMSE 26.845; baseline MAE 22.739; R2 0.040; coverage 0.82, width 75.98 |
| 4 | risk_fw | E2 | standard | PR-AUC 0.696 [0.680, 0.713]; ROC-AUC 0.756 [0.746, 0.767] | base rate 0.402; Brier 0.192; log loss 0.568; cal. slope 1.07; ECE 0.020; precision/recall at capacity 0.85/0.21 |
| 4 | letter | C1 | standard + weekly patterns | QWK 0.324 [0.303, 0.342] | exact 0.620; within one 0.992; log loss 0.866 (grade mix 0.968); macro-F1 0.426 |
| 4 | score_proxy | C1 | standard | MAE 17.616 [17.273, 17.950] | RMSE 23.272; baseline MAE 22.130; R2 0.277; coverage 0.78, width 55.51 |
| 8 | risk_fw | E1 | standard | PR-AUC 0.742 [0.729, 0.757]; ROC-AUC 0.797 [0.787, 0.806] | base rate 0.379; Brier 0.171; log loss 0.515; cal. slope 0.95; ECE 0.025; precision/recall at capacity 0.93/0.24 |
| 8 | letter | B1 | standard | QWK 0.395 [0.372, 0.416] | exact 0.622; within one 0.991; log loss 0.828 (grade mix 0.968); macro-F1 0.510 |
| 8 | score_proxy | C1 | standard | MAE 13.648 [13.347, 13.886] | RMSE 18.614; baseline MAE 15.456; R2 0.538; coverage 0.80, width 46.07 |
| 12 | risk_fw | E1 | standard | PR-AUC 0.768 [0.755, 0.781]; ROC-AUC 0.824 [0.814, 0.834] | base rate 0.357; Brier 0.154; log loss 0.472; cal. slope 1.20; ECE 0.024; precision/recall at capacity 0.96/0.27 |
| 12 | letter | C1 | standard | QWK 0.477 [0.459, 0.492] | exact 0.671; within one 0.995; log loss 0.732 (grade mix 0.968); macro-F1 0.543 |
| 12 | score_proxy | C1 | standard | MAE 10.365 [10.090, 10.657] | RMSE 15.060; baseline MAE 12.182; R2 0.698; coverage 0.80, width 34.08 |
| 16 | risk_fw | E2 | standard | PR-AUC 0.785 [0.772, 0.799]; ROC-AUC 0.848 [0.838, 0.857] | base rate 0.337; Brier 0.143; log loss 0.441; cal. slope 0.97; ECE 0.046; precision/recall at capacity 0.95/0.28 |
| 16 | letter | C1 | standard + weekly patterns | QWK 0.461 [0.439, 0.481] | exact 0.675; within one 0.987; log loss 0.724 (grade mix 0.968); macro-F1 0.536 |
| 16 | score_proxy | C1 | standard | MAE 9.502 [9.238, 9.715] | RMSE 14.284; baseline MAE 10.353; R2 0.728; coverage 0.73, width 25.74 |

## kuleuven (`kuleuven-20261028T055813Z`)

Split: train terms 1819-S1, 1819-S2; calibration/selection term(s) 1920-S1, 1920-S2; held-out test term(s) 2021-S1, 2021-S2. Seed 42, backend lightgbm, monotone constraints True, score release lags none.

Not supported by this dataset (no metric is produced): term_gpa (KU Leuven data contain binned course exam grades only; no GPA.); risk_gpa (No GPA in this dataset.); score_proxy (Exam grades are released only as bins.)

| Week | Target | Selected | Features | Primary [95% CI] | Other test metrics |
|---|---|---|---|---|---|
| 0 | risk_fw | B0 (no skill: baseline shown) | standard | PR-AUC 0.455 [0.430, 0.478]; ROC-AUC 0.500 [0.500, 0.500] | base rate 0.455; Brier 0.250; log loss 0.694; cal. slope n/a; ECE 0.048; precision/recall at capacity 0.56/0.12 |
| 0 | letter | B0 (no skill: baseline shown) | standard | QWK 0.000 [0.000, 0.000] | exact 0.301; within one 0.448; log loss 1.555 (grade mix 1.555); macro-F1 0.092 |
| 4 | risk_fw | E1 | standard | PR-AUC 0.634 [0.591, 0.670]; ROC-AUC 0.681 [0.651, 0.711] | base rate 0.455; Brier 0.238; log loss 0.687; cal. slope 0.68; ECE 0.121; precision/recall at capacity 0.74/0.16 |
| 4 | letter | B1 | standard | QWK 0.288 [0.240, 0.329] | exact 0.299; within one 0.562; log loss 1.580 (grade mix 1.555); macro-F1 0.248 |
| 8 | risk_fw | E2 | standard | PR-AUC 0.657 [0.618, 0.694]; ROC-AUC 0.700 [0.669, 0.724] | base rate 0.455; Brier 0.225; log loss 0.641; cal. slope 0.77; ECE 0.072; precision/recall at capacity 0.76/0.17 |
| 8 | letter | B1 | standard | QWK 0.299 [0.251, 0.335] | exact 0.292; within one 0.566; log loss 1.548 (grade mix 1.555); macro-F1 0.242 |
| 12 | risk_fw | E1 | standard | PR-AUC 0.716 [0.681, 0.750]; ROC-AUC 0.753 [0.724, 0.778] | base rate 0.455; Brier 0.202; log loss 0.589; cal. slope 1.10; ECE 0.031; precision/recall at capacity 0.85/0.19 |
| 12 | letter | B1 | standard | QWK 0.397 [0.352, 0.445] | exact 0.351; within one 0.647; log loss 1.462 (grade mix 1.555); macro-F1 0.271 |
| 16 | risk_fw | E2 | standard | PR-AUC 0.735 [0.695, 0.765]; ROC-AUC 0.759 [0.734, 0.784] | base rate 0.455; Brier 0.199; log loss 0.584; cal. slope 1.22; ECE 0.045; precision/recall at capacity 0.86/0.19 |
| 16 | letter | B1 | standard | QWK 0.450 [0.408, 0.491] | exact 0.353; within one 0.660; log loss 1.463 (grade mix 1.555); macro-F1 0.295 |

## sed (`sed-20261028T061933Z`)

Split: whole courses held out within one term: 1387 training courses; 512 calibration/selection courses; 443 held-out test courses. Seed 42, backend lightgbm, monotone constraints True, score release lags none.

Not supported by this dataset (no metric is produced): term_gpa (SED has one semester, no credits and no GPA records; not supported by this dataset.); risk_gpa (No GPA in this dataset.)

| Week | Target | Selected | Features | Primary [95% CI] | Other test metrics |
|---|---|---|---|---|---|
| 0 | risk_fw | B1 | standard | PR-AUC 0.032 [0.026, 0.042]; ROC-AUC 0.753 [0.722, 0.784] | base rate 0.011; Brier 0.010; log loss 0.054; cal. slope 1.13; ECE 0.000; precision/recall at capacity 0.04/0.37 |
| 0 | letter | C1 | standard | QWK 0.252 [0.243, 0.261] | exact 0.235; within one 0.584; log loss 1.884 (grade mix 1.993); macro-F1 0.084 |
| 0 | score_proxy | C1 | standard | MAE 8.589 [8.451, 8.728] | RMSE 12.171; baseline MAE 9.873; R2 0.127; coverage 0.80, width 26.99 |
| 4 | risk_fw | E1 | standard | PR-AUC 0.060 [0.041, 0.086]; ROC-AUC 0.785 [0.749, 0.820] | base rate 0.011; Brier 0.010; log loss 0.052; cal. slope 1.38; ECE 0.000; precision/recall at capacity 0.04/0.41 |
| 4 | letter | B1 | standard | QWK 0.270 [0.260, 0.280] | exact 0.244; within one 0.611; log loss 1.866 (grade mix 1.993); macro-F1 0.092 |
| 4 | score_proxy | C1 | standard | MAE 8.410 [8.283, 8.545] | RMSE 11.883; baseline MAE 9.873; R2 0.168; coverage 0.81, width 27.04 |
| 8 | risk_fw | E1 | standard | PR-AUC 0.108 [0.073, 0.158]; ROC-AUC 0.821 [0.791, 0.848] | base rate 0.011; Brier 0.010; log loss 0.050; cal. slope 1.44; ECE 0.001; precision/recall at capacity 0.05/0.48 |
| 8 | letter | B1 | standard | QWK 0.266 [0.257, 0.275] | exact 0.246; within one 0.614; log loss 1.866 (grade mix 1.993); macro-F1 0.093 |
| 8 | score_proxy | B1 | standard | MAE 8.589 [8.461, 8.717] | RMSE 11.855; baseline MAE 9.873; R2 0.171; coverage 0.81, width 27.24 |
| 12 | risk_fw | E1 | standard + weekly patterns | PR-AUC 0.164 [0.108, 0.228]; ROC-AUC 0.829 [0.797, 0.858] | base rate 0.011; Brier 0.010; log loss 0.048; cal. slope 1.24; ECE 0.002; precision/recall at capacity 0.06/0.56 |
| 12 | letter | B1 | standard | QWK 0.269 [0.261, 0.278] | exact 0.240; within one 0.614; log loss 1.866 (grade mix 1.993); macro-F1 0.090 |
| 12 | score_proxy | C1 | standard | MAE 8.535 [8.403, 8.663] | RMSE 11.925; baseline MAE 9.873; R2 0.162; coverage 0.79, width 26.24 |
| 16 | risk_fw | E1 | standard + weekly patterns | PR-AUC 0.229 [0.164, 0.292]; ROC-AUC 0.830 [0.797, 0.860] | base rate 0.011; Brier 0.009; log loss 0.047; cal. slope 1.13; ECE 0.002; precision/recall at capacity 0.06/0.56 |
| 16 | letter | C1 | standard | QWK 0.295 [0.285, 0.305] | exact 0.187; within one 0.568; log loss 1.976 (grade mix 1.993); macro-F1 0.075 |
| 16 | score_proxy | C1 | standard | MAE 8.442 [8.314, 8.573] | RMSE 11.736; baseline MAE 9.873; R2 0.188; coverage 0.79, width 26.37 |

## synthetic (`synthetic-20261028T065059Z`)

Split: train terms SYN-T1, SYN-T2, SYN-T3, SYN-T4, SYN-T5, SYN-T6; calibration/selection term(s) SYN-T7; held-out test term(s) SYN-T8. Seed 42, backend lightgbm, monotone constraints True, score release lags {'default': 7.0}.

Not supported by this dataset (no metric is produced): score_proxy (Not needed: the true final mark and GPA exist in this dataset.)

| Week | Target | Selected | Features | Primary [95% CI] | Other test metrics |
|---|---|---|---|---|---|
| 0 | risk_fw | E1 | standard | PR-AUC 0.405 [0.343, 0.455]; ROC-AUC 0.728 [0.690, 0.754] | base rate 0.202; Brier 0.144; log loss 0.451; cal. slope 0.98; ECE 0.021; precision/recall at capacity 0.51/0.25 |
| 0 | letter | B1 | standard | QWK 0.435 [0.389, 0.480] | exact 0.153; within one 0.438; log loss 2.129 (grade mix 2.294); macro-F1 0.126 |
| 0 | term_gpa | C1 | standard | MAE 0.754 [0.709, 0.799] | RMSE 0.961; baseline MAE 0.830; R2 0.294; coverage 0.80, width 2.42 |
| 0 | risk_gpa | E2 | standard | PR-AUC 0.701 [0.634, 0.757]; ROC-AUC 0.803 [0.767, 0.834] | base rate 0.360; Brier 0.172; log loss n/a; cal. slope 1.17; ECE 0.051; precision/recall at capacity 0.84/0.23 |
| 4 | risk_fw | E1 | standard | PR-AUC 0.665 [0.600, 0.709]; ROC-AUC 0.871 [0.852, 0.885] | base rate 0.199; Brier 0.104; log loss 0.334; cal. slope 0.99; ECE 0.015; precision/recall at capacity 0.77/0.39 |
| 4 | letter | B1 | standard | QWK 0.750 [0.720, 0.774] | exact 0.320; within one 0.672; log loss 1.743 (grade mix 2.293); macro-F1 0.277 |
| 4 | term_gpa | C1 | standard | MAE 0.352 [0.329, 0.377] | RMSE 0.490; baseline MAE 0.728; R2 0.817; coverage 0.80, width 1.16 |
| 4 | risk_gpa | E1 | standard | PR-AUC 0.924 [0.899, 0.948]; ROC-AUC 0.952 [0.937, 0.966] | base rate 0.360; Brier 0.081; log loss n/a; cal. slope 1.04; ECE 0.039; precision/recall at capacity 1.00/0.28 |
| 8 | risk_fw | E1 | standard | PR-AUC 0.647 [0.594, 0.694]; ROC-AUC 0.883 [0.861, 0.899] | base rate 0.152; Brier 0.083; log loss 0.286; cal. slope 0.72; ECE 0.024; precision/recall at capacity 0.69/0.46 |
| 8 | letter | B1 | standard | QWK 0.788 [0.759, 0.808] | exact 0.347; within one 0.711; log loss 1.661 (grade mix 2.293); macro-F1 0.291 |
| 8 | term_gpa | C1 | standard | MAE 0.326 [0.302, 0.348] | RMSE 0.459; baseline MAE 0.553; R2 0.839; coverage 0.80, width 1.06 |
| 8 | risk_gpa | E1 | standard | PR-AUC 0.928 [0.905, 0.948]; ROC-AUC 0.954 [0.939, 0.967] | base rate 0.360; Brier 0.078; log loss n/a; cal. slope 0.88; ECE 0.038; precision/recall at capacity 1.00/0.28 |
| 12 | risk_fw | E1 | standard | PR-AUC 0.679 [0.621, 0.718]; ROC-AUC 0.891 [0.869, 0.907] | base rate 0.152; Brier 0.080; log loss 0.272; cal. slope 0.71; ECE 0.029; precision/recall at capacity 0.72/0.47 |
| 12 | letter | B1 | standard | QWK 0.819 [0.792, 0.840] | exact 0.418; within one 0.785; log loss 1.564 (grade mix 2.293); macro-F1 0.350 |
| 12 | term_gpa | C1 | standard | MAE 0.294 [0.275, 0.314] | RMSE 0.422; baseline MAE 0.396; R2 0.864; coverage 0.82, width 1.00 |
| 12 | risk_gpa | E2 | standard | PR-AUC 0.940 [0.919, 0.960]; ROC-AUC 0.959 [0.945, 0.973] | base rate 0.360; Brier 0.071; log loss n/a; cal. slope 0.78; ECE 0.038; precision/recall at capacity 0.99/0.27 |
| 16 | risk_fw | E1 | standard | PR-AUC 0.753 [0.705, 0.792]; ROC-AUC 0.907 [0.889, 0.922] | base rate 0.152; Brier 0.068; log loss 0.232; cal. slope 0.77; ECE 0.023; precision/recall at capacity 0.83/0.55 |
| 16 | letter | B1 | standard | QWK 0.881 [0.862, 0.896] | exact 0.541; within one 0.899; log loss 1.345 (grade mix 2.293); macro-F1 0.491 |
| 16 | term_gpa | C1 | standard | MAE 0.233 [0.213, 0.256] | RMSE 0.372; baseline MAE 0.269; R2 0.894; coverage 0.81, width 0.81 |
| 16 | risk_gpa | E2 | standard | PR-AUC 0.959 [0.942, 0.972]; ROC-AUC 0.969 [0.954, 0.981] | base rate 0.360; Brier 0.060; log loss n/a; cal. slope 0.91; ECE 0.026; precision/recall at capacity 1.00/0.28 |
