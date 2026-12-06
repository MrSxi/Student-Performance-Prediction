# Final before/after: strict evaluation (development test)

Baseline = artifacts named in `Model/_rollback/.../LATEST_POINTERS.txt`; final = current LATEST. Same rows, same splits, same cut-offs. Differences are final minus baseline, with 95% paired student-cluster bootstrap intervals (500 resamples). These test terms were inspected during development (development test). SYNTHETIC is a pipeline check, not evidence.


## oulad: `oulad-20261027T204433Z` -> `oulad-20261028T060005Z` (grade summary rule: argmax)

| Week | Target | Model before -> after | Primary metric before -> after | Change [95% CI] | Trade-offs and guardrails |
|---|---|---|---|---|---|
| 0 | risk | B1 -> B1 | PR-AUC 0.576 -> 0.576 | +0.000 [+0.000, +0.000] | ROC-AUC 0.625 -> 0.625; Brier 0.2395 -> 0.2395; log loss 0.6726 -> 0.6726 |
| 0 | grade | C1 -> C1 | QWK 0.101 -> 0.101 | +0.000 [+0.000, +0.000] | exact 0.579 -> 0.579; within one 0.995 -> 0.995; log loss 0.934 -> 0.934 |
| 0 | mark | C1 -> C1 | MAE 20.29 -> 20.29 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.82 -> 0.82 |
| 4 | risk | C1 -> E2 | PR-AUC 0.678 -> 0.696 | +0.018 [+0.015, +0.021] | ROC-AUC 0.750 -> 0.756; Brier 0.1962 -> 0.1925; log loss 0.5782 -> 0.5676 |
| 4 | grade | C1 -> C1 | QWK 0.324 -> 0.324 | +0.000 [+0.000, +0.000] | exact 0.620 -> 0.620; within one 0.992 -> 0.992; log loss 0.866 -> 0.866 |
| 4 | mark | C1 -> C1 | MAE 17.62 -> 17.62 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.78 -> 0.78 |
| 8 | risk | E1 -> E1 | PR-AUC 0.742 -> 0.742 | +0.000 [+0.000, +0.000] | ROC-AUC 0.797 -> 0.797; Brier 0.1712 -> 0.1712; log loss 0.5149 -> 0.5149 |
| 8 | grade | B1 -> B1 | QWK 0.395 -> 0.395 | +0.000 [+0.000, +0.000] | exact 0.622 -> 0.622; within one 0.991 -> 0.991; log loss 0.828 -> 0.828 |
| 8 | mark | C1 -> C1 | MAE 13.65 -> 13.65 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.80 -> 0.80 |
| 12 | risk | E1 -> E1 | PR-AUC 0.768 -> 0.768 | +0.000 [+0.000, +0.000] | ROC-AUC 0.824 -> 0.824; Brier 0.1545 -> 0.1545; log loss 0.4718 -> 0.4718 |
| 12 | grade | C1 -> C1 | QWK 0.477 -> 0.477 | +0.000 [+0.000, +0.000] | exact 0.671 -> 0.671; within one 0.995 -> 0.995; log loss 0.732 -> 0.732 |
| 12 | mark | C1 -> C1 | MAE 10.37 -> 10.37 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.80 -> 0.80 |
| 16 | risk | C1 -> E2 | PR-AUC 0.766 -> 0.785 | +0.019 [+0.017, +0.022] | ROC-AUC 0.847 -> 0.848; Brier 0.1441 -> 0.1428; log loss 0.4463 -> 0.4411 |
| 16 | grade | C1 -> C1 | QWK 0.461 -> 0.461 | +0.000 [+0.000, +0.000] | exact 0.675 -> 0.675; within one 0.987 -> 0.987; log loss 0.724 -> 0.724 |
| 16 | mark | C1 -> C1 | MAE 9.50 -> 9.50 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.73 -> 0.73 |

## kuleuven: `kuleuven-20261027T210905Z` -> `kuleuven-20261028T055813Z` (grade summary rule: argmax)

| Week | Target | Model before -> after | Primary metric before -> after | Change [95% CI] | Trade-offs and guardrails |
|---|---|---|---|---|---|
| 0 | risk | B0 -> B0 | PR-AUC 0.455 -> 0.455 | +0.000 [+0.000, +0.000] | ROC-AUC 0.500 -> 0.500; Brier 0.2503 -> 0.2503; log loss 0.6937 -> 0.6937 |
| 0 | grade | B0 -> B0 | QWK 0.000 -> 0.000 | +0.000 [+0.000, +0.000] | exact 0.301 -> 0.301; within one 0.448 -> 0.448; log loss 1.555 -> 1.555 |
| 4 | risk | E1 -> E1 | PR-AUC 0.634 -> 0.634 | +0.000 [+0.000, +0.000] | ROC-AUC 0.681 -> 0.681; Brier 0.2381 -> 0.2381; log loss 0.6868 -> 0.6868 |
| 4 | grade | B1 -> B1 | QWK 0.288 -> 0.288 | +0.000 [+0.000, +0.000] | exact 0.299 -> 0.299; within one 0.562 -> 0.562; log loss 1.580 -> 1.580 |
| 8 | risk | E1 -> E2 | PR-AUC 0.659 -> 0.657 | -0.002 [-0.012, +0.010] | ROC-AUC 0.702 -> 0.700; Brier 0.2232 -> 0.2248; log loss 0.6435 -> 0.6406 |
| 8 | grade | B1 -> B1 | QWK 0.299 -> 0.299 | +0.000 [+0.000, +0.000] | exact 0.292 -> 0.292; within one 0.566 -> 0.566; log loss 1.548 -> 1.548 |
| 12 | risk | E1 -> E1 | PR-AUC 0.716 -> 0.716 | +0.000 [+0.000, +0.000] | ROC-AUC 0.753 -> 0.753; Brier 0.2016 -> 0.2016; log loss 0.5890 -> 0.5890 |
| 12 | grade | B1 -> B1 | QWK 0.397 -> 0.397 | +0.000 [+0.000, +0.000] | exact 0.351 -> 0.351; within one 0.647 -> 0.647; log loss 1.462 -> 1.462 |
| 16 | risk | E1 -> E2 | PR-AUC 0.734 -> 0.735 | +0.002 [-0.009, +0.013] | ROC-AUC 0.753 -> 0.759; Brier 0.1984 -> 0.1994; log loss 0.5822 -> 0.5841 |
| 16 | grade | B1 -> B1 | QWK 0.450 -> 0.450 | +0.000 [+0.000, +0.000] | exact 0.353 -> 0.353; within one 0.660 -> 0.660; log loss 1.463 -> 1.463 |

## sed: `sed-20261027T211607Z` -> `sed-20261028T061933Z` (grade summary rule: expected)

| Week | Target | Model before -> after | Primary metric before -> after | Change [95% CI] | Trade-offs and guardrails |
|---|---|---|---|---|---|
| 0 | risk | B1 -> B1 | PR-AUC 0.032 -> 0.032 | +0.000 [+0.000, +0.000] | ROC-AUC 0.753 -> 0.753; Brier 0.0103 -> 0.0103; log loss 0.0542 -> 0.0542 |
| 0 | grade | C1 -> C1 | QWK 0.084 -> 0.252 | +0.168 [+0.158, +0.178] | exact 0.323 -> 0.235; within one 0.615 -> 0.584; log loss 1.906 -> 1.906 |
| 0 | mark | C1 -> C1 | MAE 8.59 -> 8.59 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.80 -> 0.80 |
| 4 | risk | E1 -> E1 | PR-AUC 0.060 -> 0.060 | +0.000 [+0.000, +0.000] | ROC-AUC 0.785 -> 0.785; Brier 0.0102 -> 0.0102; log loss 0.0525 -> 0.0525 |
| 4 | grade | B1 -> B1 | QWK 0.080 -> 0.270 | +0.190 [+0.182, +0.197] | exact 0.312 -> 0.244; within one 0.584 -> 0.611; log loss 1.866 -> 1.866 |
| 4 | mark | C1 -> C1 | MAE 8.41 -> 8.41 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.81 -> 0.81 |
| 8 | risk | E1 -> E1 | PR-AUC 0.108 -> 0.108 | +0.000 [+0.000, +0.000] | ROC-AUC 0.821 -> 0.821; Brier 0.0101 -> 0.0101; log loss 0.0503 -> 0.0503 |
| 8 | grade | B1 -> B1 | QWK 0.093 -> 0.266 | +0.173 [+0.166, +0.181] | exact 0.314 -> 0.246; within one 0.587 -> 0.614; log loss 1.866 -> 1.866 |
| 8 | mark | B1 -> B1 | MAE 8.59 -> 8.59 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.81 -> 0.81 |
| 12 | risk | E1 -> E1 | PR-AUC 0.164 -> 0.164 | +0.000 [+0.000, +0.000] | ROC-AUC 0.829 -> 0.829; Brier 0.0098 -> 0.0098; log loss 0.0480 -> 0.0480 |
| 12 | grade | B1 -> B1 | QWK 0.104 -> 0.269 | +0.165 [+0.158, +0.173] | exact 0.312 -> 0.240; within one 0.585 -> 0.614; log loss 1.866 -> 1.866 |
| 12 | mark | C1 -> C1 | MAE 8.54 -> 8.54 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.79 -> 0.79 |
| 16 | risk | E1 -> E1 | PR-AUC 0.229 -> 0.229 | +0.000 [+0.000, +0.000] | ROC-AUC 0.830 -> 0.830; Brier 0.0094 -> 0.0094; log loss 0.0465 -> 0.0465 |
| 16 | grade | C1 -> C1 | QWK 0.247 -> 0.295 | +0.048 [+0.035, +0.061] | exact 0.309 -> 0.187; within one 0.612 -> 0.568; log loss 2.035 -> 2.035 |
| 16 | mark | C1 -> C1 | MAE 8.44 -> 8.44 | +0.00 [+0.00, +0.00] | 80% interval coverage 0.79 -> 0.79 |

## synthetic: `synthetic-20261027T211049Z` -> `synthetic-20261028T065059Z` (grade summary rule: median)

| Week | Target | Model before -> after | Primary metric before -> after | Change [95% CI] | Trade-offs and guardrails |
|---|---|---|---|---|---|
| 0 | risk | E1 -> E1 | PR-AUC 0.405 -> 0.405 | +0.000 [+0.000, +0.000] | ROC-AUC 0.728 -> 0.728; Brier 0.1438 -> 0.1438; log loss 0.4510 -> 0.4510 |
| 0 | grade | C1 -> B1 | QWK 0.454 -> 0.435 | -0.019 [-0.049, +0.009] | exact 0.233 -> 0.153; within one 0.484 -> 0.438; log loss 2.228 -> 2.129 |
| 4 | risk | E1 -> E1 | PR-AUC 0.665 -> 0.665 | +0.000 [+0.000, +0.000] | ROC-AUC 0.871 -> 0.871; Brier 0.1044 -> 0.1044; log loss 0.3336 -> 0.3336 |
| 4 | grade | B1 -> B1 | QWK 0.725 -> 0.750 | +0.025 [+0.014, +0.035] | exact 0.372 -> 0.320; within one 0.678 -> 0.672; log loss 1.743 -> 1.743 |
| 8 | risk | E1 -> E1 | PR-AUC 0.647 -> 0.647 | +0.000 [+0.000, +0.000] | ROC-AUC 0.883 -> 0.883; Brier 0.0828 -> 0.0828; log loss 0.2864 -> 0.2864 |
| 8 | grade | B1 -> B1 | QWK 0.763 -> 0.788 | +0.025 [+0.019, +0.031] | exact 0.396 -> 0.347; within one 0.711 -> 0.711; log loss 1.661 -> 1.661 |
| 12 | risk | E1 -> E1 | PR-AUC 0.679 -> 0.679 | +0.000 [+0.000, +0.000] | ROC-AUC 0.891 -> 0.891; Brier 0.0796 -> 0.0796; log loss 0.2718 -> 0.2718 |
| 12 | grade | B1 -> B1 | QWK 0.801 -> 0.819 | +0.018 [+0.012, +0.023] | exact 0.448 -> 0.418; within one 0.771 -> 0.785; log loss 1.564 -> 1.564 |
| 16 | risk | E1 -> E1 | PR-AUC 0.753 -> 0.753 | +0.000 [+0.000, +0.000] | ROC-AUC 0.907 -> 0.907; Brier 0.0678 -> 0.0678; log loss 0.2321 -> 0.2321 |
| 16 | grade | B1 -> B1 | QWK 0.874 -> 0.881 | +0.006 [+0.004, +0.009] | exact 0.525 -> 0.541; within one 0.879 -> 0.899; log loss 1.345 -> 1.345 |
