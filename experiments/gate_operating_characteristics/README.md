# How often does the regression gate get it wrong?

**Question.** A CI gate makes two kinds of mistakes: failing a change that did not hurt (people learn to ignore it) and passing one that did (it is decoration). How often does each gate rule make each mistake, and how does that depend on the size of the eval suite?

**This is a simulation.** No model was run. Paired 0/1 scores (exact match) are generated with a known true drop, and every trial runs the real `llmeval.gate.gate_scores`.

## Setup

```bash
python scripts/simulate_gate.py --trials 1000 --out experiments/gate_operating_characteristics/results.json
```

- Baseline accuracy 0.85. 10% of samples are discordant (one system right, the other wrong), split so the candidate's true accuracy is 0.85 minus the drop: P(loss) = (0.10 + drop) / 2, P(win) = (0.10 - drop) / 2. A 10% discordance is in the range two prompt versions of the same model show.
- Suite sizes 50, 200 and 1,000 samples; true drops 0 to 0.08; 1,000 simulated suites per cell. Monte Carlo standard error: 0.007 for a rate near 0.05, at most 0.016.
- alpha 0.05. `no_significant_drop` with margin 0; `non_inferior` with margin 0.03. 2,000 sign flips per Monte Carlo test (exact enumeration when at most 16 samples differ), 2,000 bootstrap draws.
- 190 s on 2 vCPUs (Intel Xeon), Python 3.13.18, numpy 2.5.3, seed 0.

## Results

**`no_significant_drop`: share of suites where the gate FAILED.** At drop 0 this is the false-fail rate (should be at most 0.05). "Predicted" is the gate's own report of the drop it detects with 80% power (median over trials).

| true drop | n = 50 | n = 200 | n = 1000 |
|---|---|---|---|
| 0.00 (false fails) | 0.011 | 0.026 | 0.043 |
| 0.01 | 0.019 | 0.078 | 0.241 |
| 0.02 | 0.033 | 0.164 | 0.584 |
| 0.03 | 0.053 | 0.284 | 0.926 |
| 0.05 | 0.120 | 0.687 | 1.000 |
| 0.08 | 0.360 | 0.980 | 1.000 |
| predicted 80%-power drop (range over rows) | 0.107 to 0.112 | 0.053 to 0.056 | 0.024 to 0.025 |

**`non_inferior` (margin 0.03): share of suites where the gate PASSED.** At drop 0 this is how often an unchanged system gets through (should be high). At drop 0.03 (equal to the margin) it is the false-pass rate (should be at most 0.05). The second column of each pair is the rule's first version, which passed when a one-sided 95% BCa bootstrap lower bound cleared -0.03.

| true drop | n = 50, sign-flip (used) | n = 50, bootstrap | n = 200, sign-flip | n = 200, bootstrap | n = 1000, sign-flip | n = 1000, bootstrap |
|---|---|---|---|---|---|---|
| 0.00 | 0.143 | 0.245 | 0.392 | 0.371 | 0.896 | 0.883 |
| 0.01 | 0.097 | 0.181 | 0.216 | 0.200 | 0.624 | 0.611 |
| 0.02 | 0.058 | 0.110 | 0.114 | 0.109 | 0.258 | 0.240 |
| **0.03 (false passes)** | **0.054** | **0.113** | 0.051 | 0.048 | 0.043 | 0.038 |
| 0.05 | 0.019 | 0.041 | 0.006 | 0.005 | 0.000 | 0.000 |
| 0.08 | 0.005 | 0.010 | 0.000 | 0.000 | 0.000 | 0.000 |

## What it means

1. **The default rule never cries wolf, and at small n it barely does anything else.** False fails stayed at or under 0.05 at every size (0.011 at n = 50: the sign-flip test is conservative when few samples differ, as the day 8 calibration found). But a 50-sample suite caught a real 5-point accuracy drop only 12% of the time and an 8-point drop 36% of the time. The 200-sample CI suite catches a 5-point drop about 69% of the time and an 8-point drop 98% of the time.
2. **The gate's own power estimate is close at n = 200 and 1,000 and optimistic at n = 50.** Predicted 80%-power drops: about 0.025 at n = 1,000 (measured power 0.58 at 0.02 and 0.93 at 0.03, so about right), about 0.055 at n = 200 (measured 0.69 at 0.05), about 0.11 at n = 50 (measured 0.36 at 0.08; 0.11 was not simulated). Same direction as the day 8 finding: the normal approximation overpromises for discrete scores with few discordant pairs. It is also estimated from the observed differences of the run being gated, so it describes this kind of change, not every change. The gate prints it as a guide, not a guarantee.
3. **Non-inferiority asks for much more data.** Proving "not worse by more than 3 points" let an unchanged system through only 14% of the time at n = 50 and 39% at n = 200; at n = 1,000 it reached 90%. With this rule a small suite fails good changes, which is why the shipped CI policy uses it only for a graded metric with a 5-point margin, and why the gate warns when the margin is tighter than the data can support.
4. **The first version of `non_inferior` was wrong at small n, and this experiment is how I found out.** With a bootstrap lower bound, a candidate that really was 3 points worse passed 11.3% of the time at n = 50, more than twice the 5% the rule promises (about 9 Monte Carlo standard errors). With only about 5 discordant pairs in 50 samples, the bootstrap distribution is lumpy and too narrow, the same undercoverage the day 8 calibration found for small n. Switching the rule to the one-sided sign-flip test on (d + margin) brought it to 0.054, 0.051 and 0.043 at the three sizes, within Monte Carlo error of 0.05, and it lost no power at n = 200 and 1,000 (0.392 vs 0.371 and 0.896 vs 0.883 for an unchanged system). It did pass fewer unchanged systems at n = 50 (0.143 vs 0.245), which is the honest price: part of the bootstrap's extra passes at n = 50 came from the same undercoverage.

## Limitations

- One score type (0/1) and one discordance rate. A higher discordance (two different models rather than two prompts) widens everything; a graded metric such as F1 narrows the gaps because more samples move a little.
- Samples are independent here. Several questions per document would need the clustered bootstrap, which the gate does not use yet.
- The sign-flip test of a shifted mean is valid asymptotically without symmetry; for 0/1 scores with margin 0 it is exactly the one-sided McNemar test (checked against scipy in `tests/test_gate.py`). With a positive margin and small n its validity rests on this simulation, which only covers this setting.
