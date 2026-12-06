# Plan: beat the best published OULAD early-warning results (written 28 Oct 2026)

## 0. Where we stand (verified, rule-selected models, OULAD, Fail or Withdrawn)

| Day | Protocol | Best published ROC-AUC | Ours [95% CI] | Gap |
|---|---|---|---|---|
| 14 | random student split | 0.747 (OPUS 2025) | 0.734 [0.721, 0.747] | -0.013 |
| 28 | random student split | 0.790 (OPUS 2025) | 0.785 [0.772, 0.796] | -0.005 (tie) |
| 28 | trained on 2013, tested on 2014 | 0.747 (Frontiers 2026) | 0.750 [0.743, 0.758] | +0.003 (tie) |
| 56 | random student split | 0.835 (OPUS 2025) | 0.822 [0.810, 0.833] | -0.013 |

The gap is small (about 0.005-0.013). Our day cut-offs are one day earlier than theirs (13, 27, 55 against 14, 28, 56).

## 1. What "beat" will mean (fixed before any work starts)

We claim "better than the published best" at a checkpoint only if all four of these hold:
1. Same event, same population, same day cut-off, and the same kind of split as the published study.
2. The pre-registered final model, chosen without the test rows, has a mean ROC-AUC above the published value over 5 repeated random student splits, and the lower 95% bound of that mean is above the published value.
3. PR-AUC is not worse than published where they report it, and our calibration (Brier, slope) is reported. They do not report calibration.
4. On our own strict term-forward test, the same model is not worse than the current tool.

The headline target is to win at days 28 and 56 and at least tie at day 14.

## 2. Phases

### Phase 1: pin down the target (about 1 day)
1. Get the full OPUS 2025 paper (only the abstract was available) and the full Frontiers 2026 article. Record exactly:
   * the population (who is excluded);
   * the cut-off day;
   * the features, especially whether demographics and early assessment scores are used;
   * the split, its size, and how many repeats;
   * the model and its tuning.
2. Search 2023-2026 for any OULAD early-warning result above these with a comparable protocol, and update the targets table.
3. Write `TARGETS.md` with one row per (study, day, protocol), labelled "full paper" or "abstract only".

*Why first:* without the exact protocol we cannot know whether the gap is real or a definitional difference. A difference in who is excluded alone can move AUC by 0.01.

### Phase 2: an exact replica harness (about 1 day)
1. Add day-based cut-offs (14, 28, 56) to the benchmark, as well as week ends. Our current cut-offs lose one day.
2. Copy each published population and exclusion rule exactly. Keep our own rule as a separate row.
3. Run every random-split protocol over **5 repeated student-grouped splits** (different seeds), and report mean ± SD. A single split can be lucky by ±0.01.
4. Keep the strict term-forward evaluation alongside, as now.

*Expected effect:* +0.003 to +0.01 at day 14, from the extra day and the matched population. This is measurement, not modelling.

### Phase 3: find where the gap comes from (about 1-2 days, diagnostic only)
Run controlled ablations on the replica harness, one factor at a time. Decisions use a validation split inside the training data only.

| Diagnostic | Question | How |
|---|---|---|
| D1 Demographics | Do published models gain from gender, age, deprivation band, disability and region? | Benchmark-only variant with these as inputs. **The tool keeps excluding them.** |
| D2 Daily resolution | Do weekly totals lose signal? | Rebuild clicks from the daily `studentVle.csv`: clicks in the last 1/3/7 days, exact days since last activity, first-access day per resource type, streaks |
| D3 Assessment detail | Are per-assessment results under-used? | Each early assessment's score and submission offset, the first computer-marked result, banked assessments |
| D4 Module effects | Do modules behave differently enough to need their own models or within-module normalisation? | Per-module models, and features normalised within each presentation |

*Why:* the H1 to H4 experiments showed that more tuning and bigger ensembles do not close the gap. The likely sources are information we do not use (D1 to D3) or structure (D4).

### Phase 4: modelling experiments (about 3-5 days, pre-registered as before)
Each one gets a hypothesis, a primary metric (validation ROC-AUC, with PR-AUC and Brier as guardrails), a keep rule (must beat the incumbent by +0.005 ROC-AUC in the mean over the 5 validation splits), and a paired comparison.

1. **M1 Daily features into the GBDT.** Keep the D2 features that pass ablation. Cheapest and most likely to help at day 14, where only two weeks of data exist.
2. **M2 Assessment-level features.** Keep the D3 features that pass. Most likely to help at day 56, after several assessments.
3. **M3 Learned stacking.** Weights for B1, C1 and RF learned by cross-fitting on the training data, instead of a plain average. Expected +0.002 to +0.005.
4. **M4 A sequence model on daily clicks.** A small GRU or 1D-CNN combined with the tabular features. It needs PyTorch, a new dependency of about 200 MB, so ask first. Reported in the literature (He 2020; Waheed 2022) but often not better than GBDT. Test only if M1-M3 leave a gap.
5. **M5 Per-module or normalised models** (from D4), if D4 shows large differences between modules.

*Note on demographics (D1):* if most of the gap comes from protected attributes, the honest, stronger claim is "matches published accuracy without using protected attributes". We would not add them to the tool. This is a fairness position worth stating in the paper.

### Phase 5: freeze and confirm (about 1 day)
1. Freeze the code, features, hyperparameters and selection rule. Record a SHA-256 hash of the pipeline files.
2. Run the frozen pipeline once on 5 **new** random split seeds that no earlier phase used, at days 14, 28 and 56, plus the 2013 → 2014 protocol.
3. Report the mean and 95% CI against the published targets, using the criteria in §1.
4. Re-run the strict term-forward evaluation, and the external checks on KU Leuven and SED, to show the gains are not specific to OULAD.

*Limitation to state:* every OULAD row has been seen during development, so new seeds reduce optimism but do not make an untouched test. If a new OULAD-like release appears, score the frozen model on it once.

### Phase 6: write-up (about 1 day)
* A results table per checkpoint: published value, ours (mean ± CI over the new seeds), and a win, tie or loss verdict.
* A separate strict-evaluation table. Never mix the two.
* An ablation table: how much each change and each information source contributed.
* Limitations: an abstract-only comparator, development-test status, and the demographics policy.

## 3. Timeline and effort

| Phase | Days | Depends on |
|---|---|---|
| 1 Targets | 1 | access to the full papers |
| 2 Replica harness | 1 | Phase 1 |
| 3 Diagnostics | 1-2 | Phase 2 |
| 4 Modelling | 3-5 | Phase 3 (M4 also needs approval for PyTorch) |
| 5 Freeze and confirm | 1 | Phase 4 |
| 6 Write-up | 1 | Phase 5 |
| **Total** | **8-11 working days** | |

## 4. Risks and how they are handled

| Risk | Handling |
|---|---|
| The OPUS methods remain unverifiable (abstract only) | Treat OPUS as "reported, unverified". Base the main claim on Frontiers 2026, whose full text is available |
| Overfitting to the benchmark through many experiments | Pre-registered rules, validation-only decisions, and new seeds for the final confirmation (Phase 5). Report every experiment, including failures |
| The gap is caused by demographics | Report it openly; frame the result as "equal accuracy without protected attributes" |
| Gains do not carry over to term-forward use | Phase 5 requires the strict evaluation not to get worse; otherwise the tool does not adopt the change |
| Effects are smaller than the noise between splits | 5 repeated splits, and a mean with a CI. Claim a tie, not a win, when the intervals overlap |

## 5. Expected outcome (honest estimate)

* Day 14: the extra day and matched population (Phase 2) plus daily features (M1) could plausibly add 0.01-0.02. **Reasonable chance of a win.**
* Day 28: already tied. Assessment detail (M2) plus stacking (M3) could add about 0.005-0.01. **Possible narrow win.**
* Day 56: the gap is 0.013. It needs assessment-level features (M2) and possibly module effects (M5). **Uncertain**, and depends on what Phase 1 reveals about the OPUS protocol.
