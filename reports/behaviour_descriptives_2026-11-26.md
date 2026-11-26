# Behavioural descriptives for the Results (n = 28)

Source:
- **Trial table:** `notes/data/behaviour_trials_2026-11-11.tsv.gz`, sub-03 to sub-30.
- **Code:** per-participant RTs from `retsupp/visualize/vss2026/plot_rt_talk.per_subject_means`, used by Fig. 1 (`fig1_paradigm_behaviour_v6`); accuracy from `retsupp/visualize/paper/behaviour_accuracy.py`.
- **Check:** every value now in the text is reproduced exactly from this table. Nothing to flag.

## 0. Definitions

**Trials.**
- **Count:** 20,040 trials (the fMRI runs: 720 per participant, 660 for sub-20 and sub-24).
- **Per run:** 60 trials. The distractor is at HP on 30, at an LP location on 18 (6 at each of the three) and absent on 12.

**Condition value per participant.**
- **Measure:** the mean response time over that participant's correct trials in the condition. It is a mean, not a median.
- **Group value:** the condition values in the text (861, 901, 874; 905, 877 ms) are the mean over the 28 participants of these per-participant means.
- **No trimming:** there is no RT trimming or outlier exclusion. Trials without a response (499) are errors, and so are left out of the RTs.
- **Response window:** on correct trials, RTs ranged from 437 to 1,500 ms (trial-level median 837 ms). The longest RTs reach the 1.5 s duration of the search display, so responses seem to end with it. I did not check this against the task code.

**Which trials go into each condition.**
- **No distractor, distractor at LP, distractor at HP:** all trials. "Distractor at LP" pools the three LP locations.
- **Target at HP, target at LP:** distractor-present trials only. On no-distractor trials the target location is not defined relative to a distractor; the Fig. 1d legend says "on trials with a distractor".
- **Accuracy:** uses the same trial sets, with all trials (correct, error and no response) in the denominator.

**Differences and tests.**
- **Per participant:** the difference between the two condition values.
- **Reported in the text:** the median of these differences over participants, with a percentile bootstrap 95% CI. The CI uses 10,000 resamples of participants (seed 0).
- **p-values:** two-sided Wilcoxon signed-rank test on the 28 paired differences.

## 1. Accuracy (% correct), across the 28 participants

**Overall:** mean 86.3%, SD 8.9 percentage points, median 90.2%, minimum 58.8%, maximum 96.7%.

**Pooled count:** 17,292 of 20,040 trials correct (86.3%). Confirmed.

| Condition | Trials (pooled) | Mean | SD |
|---|---|---|---|
| No distractor | 4,008 | 89.5 | 9.9 |
| Distractor at LP | 6,012 | 83.6 | 9.5 |
| Distractor at HP | 10,020 | 86.6 | 8.5 |
| Target at HP (distractor trials) | 4,008 | 83.5 | 9.7 |
| Target at LP (distractor trials) | 12,024 | 86.2 | 8.7 |

## 2. Response times on correct trials (ms), across the 28 participants

Participant-level value: the mean over the participant's correct trials (point 0).

| Condition | Mean | SD | Median | Min | Max |
|---|---|---|---|---|---|
| No distractor | 861 | 105 | 846 | 693 | 1064 |
| Distractor at LP | 901 | 103 | 889 | 725 | 1118 |
| Distractor at HP | 874 | 99 | 873 | 696 | 1085 |
| Target at HP (distractor trials) | 905 | 103 | 899 | 714 | 1141 |
| Target at LP (distractor trials) | 877 | 99 | 871 | 704 | 1082 |

**Overall RT on correct trials:** mean 879 ms, SD 100 ms (participant means over all correct trials).

## 3. Paired differences, across the 28 participants

| Contrast | Mean | SD | Median [95% CI] (as in the text) | Participants > 0 | Wilcoxon p | Matches text |
|---|---|---|---|---|---|---|
| RT, distractor at LP − no distractor (ms) | +40.0 | 25.9 | +42.6 [+27.0, +50.7] | 26 of 28 | 1.0 × 10⁻⁷ | yes |
| RT, distractor at HP − distractor at LP (ms) | −26.6 | 16.6 | −25.0 [−32.4, −20.0] | 0 of 28 | 7.5 × 10⁻⁹ | yes |
| RT, distractor at HP − no distractor (ms) | +13.4 | 22.4 | +14.6 [+0.3, +21.7] | 19 of 28 | .0041 | yes |
| RT, target at HP − target at LP (ms) | +27.3 | 23.0 | +24.3 [+18.5, +36.4] | 24 of 28 | 1.5 × 10⁻⁶ | yes |
| Accuracy, distractor at HP − distractor at LP (points) | +3.0 | 2.9 | +2.3 [+1.3, +4.4] | 24 of 28 | 6.7 × 10⁻⁵ | yes |
| Accuracy, distractor at LP − no distractor (points) | −5.8 | 5.0 | −5.2 [−6.1, −3.7] | 2 of 28 | 1.0 × 10⁻⁵ | yes |
| Accuracy, target at HP − target at LP (points) | −2.7 | 3.8 | −2.0 [−3.5, −1.3] | 6 of 28 | .0011 | yes |

**The means differ from the medians by up to 2.6 ms and 0.7 points.** The text reports medians, so nothing needs changing. If the text gives mean ± SD anywhere, use the means in this table, not the medians.

## 4. Sentence to paste

> "Participants responded correctly on 86.3% of trials on average (SD 8.9 percentage points, range 58.8 to 96.7%; 17,292 of 20,040 trials in total)."

Optional addition for the Methods:

> "Response times are each participant's mean over correct trials in each condition, without trimming; trials without a response counted as errors. Target-location conditions include only trials with a distractor."
