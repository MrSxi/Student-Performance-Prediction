# Early Warning of Student Failure: Research and Tool

Research project by **Amir Besher** (American University of Ras Al Khaimah, AURAK).

Can a university tell, early in the term, which students are likely to fail or withdraw, while there is still time
to help them? This project answers that question in two parts:

1. **A systematic literature review** of 42 studies on student performance prediction (2012–2026).
2. **A working early-warning tool** that gives each student a calibrated risk at weeks 0, 4, 8, 12 and 16 of the
   term, tested on three public datasets from three countries and compared fairly with recent published results.

**[Watch the dashboard tour (video)](demo/Dashboard_Tutorial.mp4)**

## Main results

Risk of failing or withdrawing, scored on students the model never saw (a later term, or courses never used in
training). ROC-AUC: 0.5 = guessing, 1.0 = perfect.

| Dataset | Country | Week 0 | Week 4 | Week 8 | Week 12 | Week 16 |
|---|---|---|---|---|---|---|
| Open University (OULAD) | United Kingdom | 0.63 | 0.76 | 0.80 | 0.82 | 0.85 |
| KU Leuven | Belgium | no data yet | 0.68 | 0.70 | 0.75 | 0.76 |
| Universiti Malaya (SED) | Malaysia | 0.75 | 0.79 | 0.82 | 0.83 | 0.83 |

**Fair comparison with the literature.** Under the exact evaluation setups of two 2026 OULAD studies (same students,
same cut-off day, same split), the tool is level with one study and ahead of the other on a random split
(0.784 vs 0.775), and level on the harder train-2013 / test-2014 split (0.751 vs 0.747). It does this **without
gender, age, region, deprivation or disability**, which add only 0.002–0.008 ROC-AUC.

## What the review found

* Published results are rarely comparable: the choice of students, prediction day and test design alone moves the
  score by up to 0.06.
* Many models predict from sensitive attributes such as gender, age, disability or poverty.
* Most studies test on a random mix of students rather than on a later cohort, which overstates real-world accuracy.

The tool was designed to address all three.

## How the tool works

* **Weekly snapshots, no look-ahead.** At week *k* the model sees only records available by the end of week *k*.
  Automated tests check this at every checkpoint.
* **Model.** An ensemble of L2 logistic regression and LightGBM gradient-boosted trees, with probabilities calibrated
  on a separate validation term, so that "30% risk" means about 3 in 10 such students fail.
* **Pre-registered model choice.** The rules for choosing between candidate models were fixed before the final test.
* **Advisor dashboard.** Class view with risk tiers and a priority list, one-student view with plain-language reasons
  and suggested actions, batch scoring, model quality pages and a printable report. An advisor reviews every flag.
* **Privacy by design.** Pseudonymous IDs only, identifiers never in URLs or logs, data stays on the local machine,
  sensitive attributes used only for fairness audits, and an append-only audit log.

## Repository layout

| Folder | Contents |
|---|---|
| [`tool/`](tool) | The early-warning tool: Python package (`src/studentpred`), dashboard (`ui/`), tests, experiment scripts, configuration and the latest trained models (`artifacts/`). Full documentation in [`tool/README.md`](tool/README.md). |
| [`research/`](research) | Decision memo, evidence ledger, coverage and limitations, the OULAD literature comparison write-up, and every experiment plan and result (`experiments/`). |
| [`literature-review/`](literature-review) | Systematic review slide decks and the list of reviewed papers. |
| [`demo/`](demo) | Video tour of the dashboard. |

## Run the dashboard

Requires Python 3.11 or newer (tested with 3.14 on Windows 10).

```bash
cd tool
python -m pip install -r requirements-lock.txt
```

On Windows, double-click `tool/Start_Dashboards.bat` to open the OULAD, KU Leuven and SED dashboards on ports 8020,
8021 and 8022. Or start one manually:

```bash
cd tool
PYTHONPATH=src python -m studentpred serve --settings config/settings_oulad.json --port 8020
```

Then open http://localhost:8020. The trained models are included, so the dashboard works without the raw data.
To retrain, download the public datasets with `python -m studentpred download <oulad|kuleuven|sed>` (see
`tool/README.md`).

## Data

All data are public and de-identified. Raw files are not redistributed here.

| Dataset | Source | Licence |
|---|---|---|
| OULAD | Kuzilek et al., *Scientific Data* 4:170171, 2017 | CC BY 4.0 |
| KU Leuven ALPACAS | Tiukhova et al., *Scientific Data* 13:548, 2026 | CC BY 4.0 |
| SED | Kassim et al., *IEEE Access* 13:23607, 2025 | BSD-3-Clause |

## Status and limits

* Results come from public data and are not evidence for any particular university. Validating the tool for AURAK
  students needs authorised institutional records and ethics approval.
* The test terms were inspected while the method was built, so a fresh, untouched term is the true final test.
* The suggested actions have not yet been tested in a trial with students.
