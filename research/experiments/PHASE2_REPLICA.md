# Phase 2: exact replica of the published OULAD protocols (5 Nov 2026)

Phase 2 of `PLAN_BEAT_LITERATURE.md`. The targets come from `TARGETS.md`.

* **Run:** `python -m studentpred replicate`. Artifact: `Model/artifacts/benchmarks/oulad-replica-20261105T152326Z` (`RESULTS.md`, `results.json`).
* **Year-split bootstrap:** `Model/experiments/temporal_bootstrap.py`.
* **Model:** the tool's own risk model and selection rule, with no tuning on any test rows.
* **Matched to each study:** population, cut-off day, score timing and evaluation design.
* **Two feature policies:**
  * **ours:** the deployed features, with no protected attributes;
  * **with protected:** adds gender, region, deprivation (IMD) band, age band and disability, as the studies do. This is for the benchmark only; the tool never uses them.

## What was built
* **Replica copy of OULAD** (`adapters/oulad.build_replica`):
  * all 32,593 enrolments;
  * the raw unregistration date for every row, so each study's own exclusion rule can be applied;
  * daily click data up to day 60;
  * protected attributes kept per enrolment.

  The standard loader was refactored to share code with it, and the standard tables were verified **identical** (all 8 tables, row for row).
* **Optional switches in the snapshot builder:** `build_snapshots(..., cutoff=, population=)`. With the defaults, the output is unchanged; a test checks this.
* **Harness:** `studentpred/replica.py`.
  * Four designs: 5-fold student-grouped CV (OPUS); 10 repeated student-grouped 80/20 splits (Frontiers); train on 2013 and test on 2014 (Frontiers); and the row-level split of the arXiv preprint.
  * Each training part keeps a 20% calibration part, grouped by student, for the tool's calibrators and selection rule.
* **Tests:** 8 new tests (116 in total, all passing). Ruff and mypy are clean.

## Population check (exact match with the papers)

| Study | Day | Their rows | Ours |
|---|---|---|---|
| OPUS | 14 / 28 / 42 / 56 | 28,061 / 27,522 / 27,012 / 26,513 | identical |
| Frontiers | before day 28 | 27,553 | identical |
| arXiv preprint | all | 32,593 | identical |

## Results under matched conditions (ROC-AUC, the model selected by the tool's rule)

| Target | Their value | Ours, no protected [95% CI] | Ours, with protected [95% CI] | Verdict |
|---|---|---|---|---|
| OPUS day 14 (CV mean, with demographics) | 0.747 | 0.738 ± 0.002 [0.735, 0.741] | 0.746 ± 0.003 [0.742, 0.750] | **tie** with protected; **behind** without (-0.009) |
| OPUS day 28 (CV mean 0.792; test 0.790; with demographics) | 0.792 | 0.786 ± 0.007 [0.778, 0.795] | 0.790 ± 0.008 [0.781, 0.799] | **tie** |
| OPUS day 28 test, demographics **excluded** (same policy as ours) | 0.778 | 0.786 [0.778, 0.795] | | **tie** (+0.008; the lower bound equals the target) |
| OPUS day 42 (CV mean, with demographics) | 0.812 | 0.806 ± 0.007 [0.797, 0.814] | 0.808 ± 0.007 [0.799, 0.817] | **tie** |
| OPUS day 56 (CV mean, with demographics) | 0.835 | 0.832 ± 0.003 [0.829, 0.835] | 0.834 ± 0.003 [0.829, 0.838] | **tie** |
| Frontiers, random split (all 22 features incl. protected; single split) | 0.7747 | **0.789** ± 0.006 [0.785, 0.793]; all 10 splits 0.781-0.797 | **0.792** ± 0.005 [0.788, 0.795]; all 10 splits ≥ 0.784 | **ahead** (+0.014 without protected attributes; +0.017 with) |
| Frontiers, 2013 → 2014 (RF, all features incl. protected) | 0.7470 | 0.750 [0.742, 0.758]* | 0.756 [0.749, 0.764]* | **tie** without; narrowly **ahead** with (+0.009) |
| arXiv preprint (row-level split, already-withdrawn students kept; **invalid target**) | 0.806 / 0.860 (days 28 / 56) | 0.845 / 0.887 | | ahead on their own protocol. The protocol itself adds about 0.055 AUC (our model under the OPUS protocol: 0.786 / 0.832) |

\* 95% student-cluster bootstrap on the single 2014 test year (2,000 resamples). The other intervals are the approximate 95% interval of the mean over the design's splits. ± is the SD across splits.

## What Phase 2 established
1. **The day-56 "gap" was a protocol artefact.** Under OPUS's exact setup (cut-off ≤ 56, their population, 5-fold grouped CV), our model scores 0.832 without protected attributes, against their 0.835 with demographics. That is a tie, not the -0.013 measured before. The earlier gap came from one day less data, a different population and CV compared against a test score.
2. **First clean win: the Frontiers random split.** Our model beats Frontiers' published 0.7747 **without using protected attributes** (0.789). All 10 repeated splits are above their value. Caveat: their value is a single split, so their own split-to-split spread (ours is ± 0.006) is unknown. The margin of about 2.5 SDs makes a real difference likely.
3. **Everywhere else it is a tie**, except OPUS day 14 without demographics, where we are 0.009 behind. At day 14, demographics carry relatively more of the signal, because there is little behaviour yet to go on.
4. **Demographics are worth only 0.002-0.008 AUC to our model.** For OPUS's model they were worth 0.012, and for Frontiers' 0.024. Our academic and behavioural features already capture most of that signal.
5. **The arXiv preprint's 0.86 comes from its protocol.** On the same flawed protocol our model reaches 0.887.

## Leads for Phases 3-4 (from this run, not yet tested)
* **Selection under year shift.** In the 2013 → 2014 design the rule picked E1 in all 5 seeds (0.750), while E2 scored 0.758 and C1 0.752-0.756. A rule or ensemble that is more robust to drift might turn this tie into a win. This must be decided without the test year.
* **Day 14 without demographics** is the only remaining loss. The candidates are the daily-resolution features (M1: exact recency, first-access timing, streaks).
* **OPUS days 28-56** are ties within about 0.003-0.006. Assessment-level features (M2) and learned stacking (M3) target exactly this.

## Not comparable / limitations
* All OULAD rows were inspected during development (development test). Phase 5 will freeze the method and score fresh split seeds once.
* OPUS's day-14, day-42 and day-56 targets are CV means on their development data. Ours are CV over all rows with the same fold structure, which is close but not identical.
* "Demographics excluded" in OPUS does not list exactly which variables were removed.
