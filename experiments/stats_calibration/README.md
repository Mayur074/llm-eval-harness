# Do the statistics in `llmeval.stats` do what they claim?

**Question.** Before using bootstrap CIs, the permutation test and the MDE formula to make claims about models, check them on data where the true answer is known.

**This is a simulation.** No model was run. The score distributions are made up to look like eval results, and the point is to validate the tools that the real experiments will use.

## Setup

```bash
python scripts/check_stats_calibration.py --trials 2000 --out experiments/stats_calibration/results.json
```

- 2,000 simulated evals per cell, 1,000 bootstrap draws per CI, 1,000 sign flips per test, seed 0.
- Monte Carlo standard error of a coverage near 0.95 with 2,000 trials: 0.005. Differences under about 0.01 are noise.
- 75 s on 2 vCPUs (Intel Xeon 2.10 GHz), Python 3.13.18, numpy 2.5.3.

Score distributions:

| name | what it imitates | true mean |
|---|---|---|
| accuracy_p0.5 | exact match at 50% | 0.5 |
| accuracy_p0.9 | exact match near the ceiling | 0.9 |
| f1_like | token F1: 40% exactly 1, 30% exactly 0, 30% Beta(2, 2) | 0.55 |
| judge_1to5_skewed | 1 to 5 judge score with probabilities 0.05, 0.05, 0.10, 0.30, 0.50 | 4.10 |

## 1. Coverage of nominal 95% intervals

Share of the 2,000 simulated evals whose interval contained the true mean.

| distribution | n | BCa | percentile | normal (mean ± 1.96 sd/√n) | Wilson |
|---|---|---|---|---|---|
| accuracy_p0.5 | 10 | 0.985 | 0.976 | 0.899 | 0.981 |
| | 30 | 0.973 | 0.962 | 0.961 | 0.961 |
| | 100 | 0.960 | 0.955 | 0.940 | 0.940 |
| | 500 | 0.954 | 0.959 | 0.949 | 0.949 |
| accuracy_p0.9 | 10 | **0.656** | **0.657** | **0.657** | 0.937 |
| | 30 | 0.951 | 0.954 | 0.817 | 0.976 |
| | 100 | 0.963 | 0.951 | 0.921 | 0.932 |
| | 500 | 0.956 | 0.954 | 0.942 | 0.956 |
| f1_like | 10 | 0.960 | 0.922 | 0.919 | |
| | 30 | 0.954 | 0.939 | 0.940 | |
| | 100 | 0.953 | 0.949 | 0.949 | |
| | 500 | 0.939 | 0.937 | 0.941 | |
| judge_1to5_skewed | 10 | 0.883 | 0.864 | 0.861 | |
| | 30 | 0.939 | 0.925 | 0.922 | |
| | 100 | 0.949 | 0.948 | 0.940 | |
| | 500 | 0.956 | 0.956 | 0.956 | |

What it shows:

- **Every resampling or normal interval fails for a small eval near the ceiling.** At n = 10 and 90% accuracy, 35% of evals (0.9^10) get every answer right. All resamples are then identical, the interval collapses to [1, 1], and it misses the true 0.9. Coverage is 0.656 for BCa, percentile and normal alike. The Wilson interval does not resample and gives [0.72, 1.0] for 10 of 10; its coverage is 0.937. This is why `metric_intervals` (and `llmeval run`) now use Wilson for any metric whose scores are all 0 or 1.
- **BCa is the better bootstrap for skewed scores at small n.** For the 1 to 5 judge score at n = 10, BCa covers 0.883 against 0.864 for percentile; for F1-like scores at n = 10, 0.960 against 0.922. From n = 100 on, all methods agree within noise.
- **Below n = 30 nothing reaches 95% on the skewed judge score.** Ten judged samples give an interval that misses about one time in eight. This is a property of the data, not a bug to fix, and it's why `llmeval compare` prints a warning under 30 paired samples.
- The f1_like row at n = 500 (0.937 to 0.941 for all three methods) is about 2 standard errors under 0.95. All three methods move together because they see the same simulated evals, so this is probably one unlucky batch of 2,000; I haven't rerun with other seeds yet.

## 2. Size of the paired permutation test

Two systems that are equally good, on questions of varying difficulty (per-question accuracy drawn from 0.1, 0.3, 0.5, 0.7, 0.9, 0.95), scored 0/1. Share of 2,000 comparisons where the test rejects at alpha = 0.05.

| n | false positive rate |
|---|---|
| 20 | 0.011 |
| 50 | 0.030 |
| 200 | 0.035 |

The test never exceeds 5%. It is conservative, most of all at small n: with 0/1 scores only the discordant pairs carry information, and a handful of them can only produce a few distinct p-values (the test is the exact McNemar test there; `tests/test_stats.py` checks it against scipy's binomial test).

## 3. Does the MDE formula deliver the promised 80% power?

0/1 differences with a 30% discordance rate (on 30% of questions exactly one system is right). The true difference is set to the minimum detectable effect that `minimum_detectable_effect` reports for each n, then 2,000 comparisons are run with the permutation test.

| n | MDE (accuracy points) | simulated power | target |
|---|---|---|---|
| 30 | 0.249 | 0.659 | 0.80 |
| 100 | 0.148 | 0.735 | 0.80 |
| 500 | 0.068 | 0.780 | 0.80 |

**The normal-approximation MDE is optimistic.** At n = 100 a difference of 14.8 points is found 74% of the time, not 80%. The gap is the same conservativeness as in section 2: a discrete test with few discordant pairs needs a bit more than the normal formula says. Closing it at n = 500 fits that explanation. In practice: treat the MDE from `llmeval power` as a lower bound, and add margin when n is below a few hundred. Experiment 3 will replace the formula with a simulation from real paired differences.

## Limitations

- One seed and synthetic distributions. Real eval scores can have clustering (several questions per document) that none of these distributions have; `bootstrap_ci(..., clusters=...)` exists for that, but its coverage is not measured here.
- Only means are checked. AUROC, precision and other ratio statistics go through `bootstrap_stat` and are not covered by this check.
- The power check uses 0/1 differences only. Continuous scores (F1, judge scores) are less discrete and should be closer to the formula, but that is not measured yet.
