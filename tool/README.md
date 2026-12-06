# Student Prediction Model: checkpoint early-warning prototype

A locally runnable research prototype that estimates, at **weeks 0, 4, 8, 12 and 16** of a term:

1. **Final term GPA** with a prediction interval
2. **Final letter grade** as probabilities over ordered grades
3. **At-risk probability** for a clearly defined event, calibrated and grouped into advisor-facing tiers

It includes the data pipeline, leakage-safe training and evaluation, a prediction service with a JSON API, and an accessible dashboard.

> **Status and limits, read first**
> * No AURAK data were used. The app runs in **sample mode** (SYNTHETIC records) or **public-data demonstration mode** (OULAD, KU Leuven).
> * Public datasets have no AURAK GPA or letter grade. Their outcomes are shown as **proxies** where labelled, and targets they cannot support are marked **"not supported by this dataset"**.
> * Nothing here validates a model for AURAK students. That requires authorised AURAK records and ethics approval (see "Institutional data").
> * Every risk flag is advisory and needs human review. The app does no automated grading, admission or discipline.

Research basis: `../research/Research_Decision_Memo.md` (decisions), `../research/Evidence_Ledger.xlsx` (sources), `../research/Coverage_and_Limitations.md` (what the evidence covers).

---

## 1. Setup

Tested only with Python 3.14.4 on Windows 10; the dependency ranges need Python 3.11 or newer. For the exact environment used for the reported results, install the lock file:

```bash
python -m pip install -r requirements-lock.txt
```

`requirements.txt` holds the supported version ranges instead (NumPy 2.x, pandas 2.2-2.x, pyarrow for the Parquet files).

```bash
python -m pip install -e .
```

The second command makes `python -m studentpred` available from any folder. Without it, run commands from this folder with `PYTHONPATH=src`.

Dependencies: numpy, pandas, pyarrow, scipy, scikit-learn, LightGBM (MIT), FastAPI, uvicorn, pydantic, openpyxl, plus pytest, httpx, ruff and mypy for development. No account, paid service, CDN or internet connection is needed at runtime. If LightGBM is missing, the code falls back to scikit-learn's `HistGradientBoosting` and records the backend in the model card.

## 2. Quick start (sample mode, SYNTHETIC data)

```bash
python -m studentpred init-config
```

```bash
python -m studentpred train --dataset synthetic
```

```bash
python -m studentpred serve
```

Open http://127.0.0.1:8000/. Training takes about 2-3 minutes. The server binds to localhost only and has its access log switched off. If you retrain while the server is running, the dashboard switches to the new model on the next request.

## 3. Public datasets (demonstration mode)

| Dataset | Command | Size | Licence | What it supports |
|---|---|---|---|---|
| OULAD (Open University, UK) | `python -m studentpred download oulad` | 44.6 MB zip | CC BY 4.0 | Risk (Fail or Withdrawn), ordinal **proxy** Fail < Pass < Distinction, coursework-score **proxy**. No GPA. |
| KU Leuven ALPACAS | `python -m studentpred download kuleuven` | 78.4 MB zip | CC BY 4.0 (dataset) | Risk (not passed at first attempt), **proxy** 5 grade bins. No GPA. External check. |
| SED (Universiti Malaya) | `python -m studentpred download sed` | 4.5 MB grades (GitHub) + 811 MB activity log (Google Drive) | BSD-3-Clause | **Real** letter grades (12, on UM's scale) and final marks 0-100: the external check for the letter-grade and mark heads. Risk = F. No GPA. One semester, so whole courses are held out. |

Each download command prints the source, size and licence and asks for confirmation. Files go to `data/raw/<dataset>/` and are never redistributed. Then run these, replacing `oulad` with `kuleuven` or `sed` as needed:

```bash
python -m studentpred prepare --dataset oulad
```

```bash
python -m studentpred train --dataset oulad
```

To switch the dashboard to that dataset, use **Settings → Active dataset** (mode follows automatically) and give a reason, or edit `config/settings.json` (`"mode": "public", "active_dataset": "oulad"`). To view two datasets side by side, copy the settings file, change the dataset in the copy, and start a second instance on another port; its audit log is written next to that file:

```bash
python -m studentpred serve --port 8001 --settings path/to/settings_oulad.json
```

To compare the risk models with published OULAD studies, run the literature-style benchmark. It re-scores the same models under the protocols those studies use (random student split, train on 2013 and test on 2014, scores visible on submission). It is for comparison only and does not change the tool or its evaluation. Results go to `artifacts/benchmarks/` (`RESULTS.md` and `results.json`):

```bash
python -m studentpred benchmark --dataset oulad
```

For an exact like-for-like comparison, the literature replica re-runs the tool's risk model under each published study's own setup: population, day cut-off, score timing and evaluation design (5-fold CV, repeated 80/20 splits, or 2013 → 2014). It uses a separate replica copy of OULAD (all 32,593 enrolments, daily clicks). It reports each target twice, with and without the protected attributes those studies use; the protected attributes appear only in this benchmark, and the tool itself never uses them. Results go to `artifacts/benchmarks/oulad-replica-*`. The targets and protocols are documented in `../research/experiments/TARGETS.md`:

```bash
python -m studentpred replicate
```

`--pool` sets which candidate feature sets the tool's rule may choose from inside each split: `standard` (default), `deployed` (standard or standard + weekly patterns, as the tool trains), or `widened` (also assessment detail, a research option that was tested and not adopted, see `../research/experiments/PHASE4_RESULTS.md`). `--policies ours` skips the protected-attribute runs. `--fold-seed` (default 42) and `--seed-offset` (default 0) draw fresh splits. With the defaults, the Phase 2 splits are reproduced exactly. Phase 5 used `--fold-seed 2026 --seed-offset 2026` (see `../research/experiments/PHASE5_RESULTS.md`). Each run also saves every split's test predictions as `predictions_<study>_day<day>_<policy>.parquet`.

SED's grades are real Universiti Malaya grades on UM's own scale, labelled "real outcome, other institution's scale" in the app; they are not AURAK grades. Its single semester has no earlier term, so the evaluation holds out whole courses (training, calibration and test courses, stratified by faculty) instead of later terms, and week 0 is a course baseline. See `docs/DATA_AND_FEATURES.md`.

## 4. Institutional data (e.g. AURAK). Disabled until approved

1. Obtain ethics review and a data-use approval.
2. Record the approval in **Settings → Institutional data-use approval** (approved, reference, approved by).
3. Place a pseudonymised extract in the normalised CSV layout in `data/raw/institutional/`. See `data/fixtures/synthetic_extract/` for an example, which is SYNTHETIC, and `docs/DATA_AND_FEATURES.md` for the schema.
4. Set the active dataset to `institutional`, confirm the grading scale, calendar and withdrawal deadline in Settings, then:

```bash
python -m studentpred train --dataset institutional
```

Without a recorded approval, loading institutional data fails with an authorisation error.

## 5. Batch scoring

```bash
python -m studentpred snapshots --dataset synthetic --checkpoint 8 --term SYN-T8 --out week8.csv
```

```bash
python -m studentpred predict --input week8.csv --out week8_predictions.csv
```

Or use **Batch scoring** in the dashboard: upload, validate, preview the column mapping and errors, score (only after you click), then download the CSV. A labelled example input is in `data/fixtures/SYNTHETIC_sample_batch_week8.csv`. Uploaded files stay in local memory for 30 minutes and are never sent elsewhere.

Batch inputs are checked rather than trusted: week-0 rows with no prior record, admission score or registration context are always scored as course baselines, whatever their `insufficient_history` column says; LMS percentile columns, if missing, are computed within the upload (with a warning); and for datasets with a term-GPA model, add `n_withdrawn_to_date` per student and term (otherwise it is assumed to be 0, with a warning).

## 6. Dashboard guide

| Page | What it shows |
|---|---|
| Home (Overview) | Data-mode banner (SYNTHETIC / public / institutional / disabled), model version and validation scope, which outputs this dataset supports, assumptions in force (legacy, provisional or user-reported), disclaimers. |
| Class view (Cohort) | Checkpoint, term and course filters; denominators and missing-data counts; risk tiers with the capacity rule spelled out; risk distribution; predicted vs retrospective grade mix; predicted term GPA; trend across checkpoints; a pseudonymous priority review list; and **How accurate was it here?**, which gives every measurable result for the selected week, term and course (risk ranking, list quality, predicted vs actual rate, Brier, High-tier hit rate and reach, grade kappa and hit rates, mark/GPA error and interval coverage), each with a plain-language verdict and comment. Selections too small to measure say so instead of showing unstable numbers. |
| One student | Pseudonymous ID search (IDs only in POST bodies, never URLs). GPA trajectory with interval, per-course risk trajectory, grade probabilities, predicted mark with its likely range, grouped plain-language reasons (marked "can change" or "background / fixed"), **Actions to help student** (suggested next steps tied to those reasons), evidence available by each checkpoint, data-quality warnings, and a collapsed retrospective outcome. **Download PDF report** gives a plain-language report for the week shown in each course (see below). |
| Score a file (Batch) | Template download, validation report, scoring, CSV download. |
| Model quality (Evaluation) | B0/B1/C1 (and E1 for risk) per checkpoint, with train, calibration and held-out test kept separate; bootstrap CIs; calibration plot; decision curve; confusion matrix; interval coverage; subgroup audit; course-transfer check. |
| Reference (Documentation) | Label definitions, grading scale, thresholds, feature dictionary (with what is never used), generated model card. |
| Settings | Calendar, checkpoints, withdrawal deadline, grading scale, GPA threshold, capacity and tiers, fairness audit, modelling options. Every save is validated and written to `config/audit_log.jsonl` with a required reason. |

Accessibility: semantic landmarks, a skip link, keyboard-operable controls, visible focus, text labels and icons alongside colour (tier badges ▲ ● ○), and a "Show data table" alternative under every chart.

**Actions and the student PDF report.** Both come from one set of fixed rules in `src/studentpred/advice.py`, so the screen and the report always agree:
* The rules turn each prediction into plain words: a level of concern, what is helping, what may be making things harder, and up to five suggested actions.
* Every action is tied to a reason group the model reported and, where useful, to the student's own record at the cut-off (for example, missing coursework or days without online activity). Outcome columns are never read.
* At a Lower level, only a couple of light-touch points the student can act on are listed.
* The suggestions are prompts for a supportive conversation, not proven interventions.

**Advisor review.** The advisor validates the suggestions in the Actions box:
* accept or reject each one, or click **Accept all**;
* add their own actions (up to 10 per course and week);
* sign with their name and **Save review**.

Reviews are stored per student, course and week, on this computer only:
* `data/advisor/reviews_<dataset>.json` holds the current reviews;
* `data/advisor/reviews_<dataset>.log.jsonl` is an append-only history (who, when, what).

Both files are git-ignored. The API is `POST /api/student/review`, POST only so student IDs stay out of addresses. Once a week is reviewed, the PDF report shows "Agreed next steps": the accepted and added actions, without the rejected ones, plus the reviewer's name and date. Unreviewed weeks are labelled "Not yet reviewed by an advisor".

The report (`POST /api/student/report`, built by `report.py` with the dependency-free `pdfwriter.py`) contains:
* the level of concern with an "about N in 100" reading;
* the most likely result and the expected mark;
* a chart of the level of concern up to the chosen week;
* the reasons in plain words;
* numbered next steps;
* a "How to read this report" box.

It leaves out technical details (model names, feature names, calibration and explanation methods). Public and synthetic data are labelled on the first page. After updating the code, restart the server (`Stop Server.bat`, then `Start Server.bat`) so the new endpoint is loaded.

## 7. Method summary

* **Snapshots**: as-of features per enrollment and checkpoint (cut-off = end of week k, day 7k-1), but never inside an offering's final-exam period: features stop the day before it, so "week 16" means "all coursework, before the final exam". Final exams are never used. A coursework item counts as submitted if it was due and submitted by the cut-off; its **score** counts only once released (a recorded release date, or the submission date plus a marking lag: 7 days by default for the sample data, 14 days for OULAD tutor-marked work). Items still being marked are "pending", not missing. Prior and course history come from earlier terms only. Week 0 uses only prior or admission information; with none, the app returns a labelled course baseline instead of an individual prediction.
* **Splits**: term-forward train → calibration → test, GroupKFold by student inside training, a course-held-out check, and no random row splits. Students can appear in more than one term (their earlier-term records are past information), so test results are also reported separately for new and returning students.
* **Model ladder** per checkpoint and head:
  * B0 explicit baseline (prior CGPA rule, historical rate by bins, course grade mix)
  * B1 interpretable (elastic net, proportional-odds logistic, L2 logistic)
  * C1 LightGBM: quantile regression with conformalized intervals; cumulative-binary ordinal with temperature-scaled probabilities; classifier with Platt or isotonic calibration, checked for suitability. Risk and grade trees use monotone constraints (risk cannot rise as coursework, attendance or prior grades rise).
  * Selection on the calibration term. A model qualifies only if it shows skill there (risk: ROC-AUC above 0.5, PR-AUC above the base rate and an accepted calibrator; grades: kappa above 0 and calibrated probabilities with lower log loss than the baseline grade mix). Among qualifying models C1 must beat the simpler ones by a margin. Risk heads then try E1 (average of the calibrated B1 and C1 probabilities) and E2 (average of the calibrated B1, C1 and a random forest); each replaces the current choice only if it beats it by the margin. One grade-summary rule per dataset (most likely, median or expected grade) is chosen on the calibration term and used for kappa, exact accuracy and the predicted grade shown. If none qualifies, the app shows a labelled baseline ("no_signal") instead of individual predictions.
  * The test term is scored once per training run, but it has been inspected during development, so its results are labelled a **development test** (optimistic), not a confirmatory one.
* **Risk event**: final F, or a withdrawal after the checkpoint. The withdrawal period is configured to close at the **end of week 8** (user-reported, to confirm with the Registrar), so from week 8 on the event is F only. A secondary event, term GPA below 2.0, is configurable.
* **Tiers** (provisional):
  * High = top-N by probability, where N = advisor capacity (default 10% of the cohort), *and* p ≥ the Elevated cut-off.
  * Elevated = p ≥ the cut-off.
  * The cut-off is 0.25, or `elevated_relative_multiplier` (default 2) times the training-term event rate if that is lower.
  * The second part only matters for rare outcomes. With SED's 1.1% fail rate, no chance reached 0.25 at weeks 4-8 and nobody was flagged. OULAD, KU Leuven and SYNTHETIC keep 0.25.
  * The Class view says in bold when the rare-outcome rule applies, when nobody is flagged, and when most students are flagged.
* **Odd results are explained where they appear**. Any measure that gets worse from one week to the next is flagged in bold with its likely cause (a model or input switch, a change in the outcome, a change in the rows measured, or variation), on the Class view and on Model quality (`alerts.py`). So are:
  * exact grade hits below always guessing the commonest grade;
  * calibration slopes far from 1;
  * week-0 results that no student is shown.
* **Fairness**: protected attributes are used for auditing only. Per group, the audit reports:
  * recall and false-positive rate at the Elevated cut-off;
  * share of the group in the capacity-limited High tier, and recall within it;
  * calibration gap and ABROCA.

  Small groups are suppressed, and datasets without audit attributes are marked "not run".

Details: `docs/DATA_AND_FEATURES.md` and the generated `artifacts/<dataset>/<version>/MODEL_CARD.md`. Copies of the cards from the last training run (21 Oct 2026, after the audit fixes) are in `docs/model_cards/MODEL_CARD_<dataset>.md`.

## 8. Tests and checks

```bash
python -m pytest
```

```bash
python -m ruff check src tests
```

```bash
python -m mypy src
```

The tests cover:
* feature cut-offs and leakage (future rows, late submissions, early scores, final exams, exam-week activity, scores released after the cut-off, current and future outcomes)
* label mapping, grade order, schema validation and error messages, and the OULAD and KU Leuven adapters on small synthetic files in their formats
* splits, models, metrics, calibration safeguards, the skill requirement for model selection and monotone constraints
* service statuses (including "no_signal" and training-time event definitions), training with a one-class checkpoint, and the batch and API upload-to-download flow

Fixtures are tiny SYNTHETIC datasets; their numbers are never reported as performance.

Full system check on the four trained datasets (artifacts, every API endpoint, every week and term, PDF reports, odd results). It never touches `config/settings.json`:

```bash
python experiments/system_check.py system_check.json
```

It writes every check and its result to the JSON file given.

## 9. Privacy and governance

* Pseudonymous IDs only. No names, contact details or free text are ingested.
* Student IDs never appear in URLs or logs, and validation messages never echo identifiers.
* Raw and derived data and the active config are git-ignored (`.gitignore`). Only the latest trained models are included, so the dashboard runs right after cloning.
* Retention guidance is configurable (default 365 days). The app never deletes files automatically.
* Predictions can be switched off in Settings; unsupported targets are blocked, never silently replaced.

## 10. Known limitations

In short:
* public-data results are not AURAK evidence
* OULAD weeks 0-16 (112 days) cover only the first 42-48% of a 234-269-day presentation
* KU Leuven grades are binned and its 2020-21 term was taught online
* explanations describe the model, not causes
* tier thresholds await the advising team. The default Elevated cut-off (0.25) is below the OULAD and KU Leuven test-term event rates (34-47%), so most test enrollments reach Elevated or High. Only the capacity-limited High tier stays selective.
* KU Leuven user IDs do not identify the same student in both courses (their results are uncorrelated), so the adapter treats each course's students separately; at week 0 these first-year students have no individual information and get a course baseline
* reported test results are a development test (the test terms were inspected while building the method)
* score release lags are assumptions where the data carry no release dates
* the GPA head has no real-data validation; on real Universiti Malaya grades (SED, LMS data only) the letter-grade head was weak (kappa 0.08-0.25; its probabilities now temperature-scaled and required to beat the grade mix), while the mark head showed modest skill with well-calibrated intervals
