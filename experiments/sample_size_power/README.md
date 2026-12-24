# How many samples does an eval need? (AlpacaEval 2.0 judge scores)

**Question.** With 50, 100, 200, 400 or 805 prompts, what difference between two systems can an LLM-judge eval actually detect? Is the normal-approximation power formula good enough to plan with, or do you need to resample real paired differences? And two design choices that change the answer: scoring with the judge's probability instead of its hard verdict, and comparing paired scores instead of two separate win rates.

This is experiment 3 from the [roadmap](../../ROADMAP.md). It uses real judge outputs and needs no model calls.

## Data

[AlpacaEval 2.0](https://github.com/tatsu-lab/alpaca_eval) (Apache-2.0), pinned to commit `cd543a1`. For each model, a GPT-4 Turbo judge (`weighted_alpaca_eval_gpt4_turbo`) compared the model's answer with the `gpt4_1106_preview` reference answer on the same 805 instructions.

- **Soft score** per instruction: the judge's probability that the model's answer is better (`preference - 1`, in [0, 1]). Its mean is the published AlpacaEval 2.0 win rate; the script checks all 18 to 1e-9 against the leaderboard CSV.
- **Hard score**: the judge's verdict, 1 if preference > 1.5, 0.5 on an exact tie (1 to 7 per model), else 0.

18 models with published annotations, from llama-2-7b-chat (win rate 4.96%) to yi-large-preview (57.47%), so 153 pairs, each scored on the same 805 instructions. `gpt-4-turbo-2024-04-09` was on my list but has no annotation file at that path (404), so it is not included. Files are pinned by sha256; the data is not committed (`--download` fetches it into `data/external/`, git-ignored).

```bash
python scripts/sample_size_power.py --download --out experiments/sample_size_power/results.json
```

1,419 s on 2 vCPUs (Intel Xeon 2.80 GHz), Python 3.13.18, numpy 2.5.3, seed 0. Every number below is copied from `results.json`.

## Method

For each pair (A worse, B better) and each scoring, the 805 paired differences `d = B - A` are treated as the population and the observed mean difference as the true one.

1. **Power at the observed difference.** Draw 2,000 datasets of n differences with replacement, run the two-sided sign-flip test (2,000 sign flips, alpha 0.05) on each, count rejections. This needs no assumption about how the effect would change. Compared with the normal formula `Phi(|delta| sqrt(n) / sd - 1.96)`.
2. **False positive rate.** The same, after moving the differences to mean 0.
3. **Resampled MDE.** The smallest true difference detected with 80% power, by bisection over effects (1,000 datasets, 1,000 sign flips, tolerance 0.001). Compared with `(1.96 + 0.84) sd / sqrt(n)`. The bisection stops up to 0.1 points above the crossing, which pushes the resampled/formula ratios up by as much as 1% at n = 100 and 3% at n = 805.
4. **Moving the effect.** Steps 2 and 3 need data with a different mean. `effect_model="shift"` subtracts and adds a constant; `"tilt"` reweights the observed values (exponential tilting) so they keep their support. Soft scores (continuous) use shift; hard verdicts (5 levels, 46% to 92% of differences exactly 0) use tilt, and their shift results are recorded alongside to show the difference.
5. **Cross-pair check of the effect models.** In practice the pilot is a different comparison from the one you are planning. For each baseline A and better models B and C, use (A, C) as the pilot and predict power for (A, B)'s gap by shift, tilt and the formula (with the pilot's sd), at n = 100 and 200. The truth is step 1 applied to (A, B) itself. Kept: targets with true power between 0.1 and 0.9, where an error changes a decision. 1,000 datasets and 1,000 sign flips each.
6. **CI width for one model**: 200 random subsets of n instructions (without replacement) for 3 models, BCa bootstrap (1,000 resamples), mean half-width.

## Results

### What each dataset size can detect

Resampled MDE in win-rate points (80% power, two-sided alpha 0.05), median over the 153 pairs, range in brackets:

| n | soft score | hard verdict | soft: resampled / formula | hard: resampled / formula |
|---|---|---|---|---|
| 50 | 15.5 [9.2, 18.6] | 21.2 [16.3, 25.3] | 1.01 [0.91, 1.07] | 1.12 [0.94, 1.46] |
| 100 | 11.0 [6.7, 13.0] | 14.0 [9.5, 16.9] | 1.00 [0.96, 1.06] | 1.06 [0.84, 1.20] |
| 200 | 7.8 [4.7, 9.1] | 9.6 [6.2, 11.6] | 1.00 [0.96, 1.05] | 1.03 [0.80, 1.13] |
| 400 | 5.5 [3.5, 6.6] | 6.7 [4.1, 8.1] | 1.00 [0.96, 1.04] | 1.00 [0.77, 1.07] |
| 805 | 3.9 [2.5, 4.5] | 4.7 [2.8, 5.8] | 1.00 [0.98, 1.05] | 1.00 [0.74, 1.05] |

The observed gaps, grouped (soft score; the required n is from the formula, which the row above shows is accurate for soft scores):

| gap between the two models | pairs | median n for 80% power | significant on all 805 | 80% power at n = 200 | 80% power at n = 805 |
|---|---|---|---|---|---|
| under 1 point | 8 | 59,482 | 0 | 0 | 0 |
| 1 to 2 points | 1 | 8,265 | 0 | 0 | 0 |
| 2 to 5 points | 19 | 638 | 19 | 0 | 15 |
| 5 to 10 points | 27 | 196 | 27 | 14 | 27 |
| over 10 points | 98 | 30 | 98 | 98 | 98 |

Three concrete pairs: Llama-3.1-70B vs Llama-3.1-405B differ by 0.02 points (p = 0.98 on all 805 instructions; the formula asks for about 18 million instructions). Claude 3 Opus vs Qwen2-72B: 0.75 points, p = 0.60. GPT-4o vs GPT-4o-mini: 6.7 points, p = 0.00005 on 805 (the smallest p a 20,000-flip test reports), but resampled power is 0.25 at n = 50, 0.43 at 100, 0.74 at 200 and 0.95 at 400.

### Does the normal formula predict power?

Formula power minus resampled power at each pair's own observed difference (positive means the formula is optimistic):

| n | soft: mean | soft: largest gap | hard: mean | hard: largest gap |
|---|---|---|---|---|
| 50 | -0.000 | 0.069 | +0.062 | +0.215 |
| 100 | +0.001 | 0.025 | +0.030 | +0.092 |
| 200 | -0.001 | 0.033 | +0.013 | +0.066 |
| 400 | -0.001 | 0.020 | +0.006 | +0.046 |
| 805 | -0.000 | 0.018 | +0.002 | +0.030 |

### False positive rate of the sign-flip test

Mean over 153 pairs, nominal 0.05:

| n | soft | soft, pairs with skewness above 1 (12 pairs) | hard, tilted (keeps ties) | hard, shifted |
|---|---|---|---|---|
| 50 | 0.051 (max 0.079) | 0.060 | 0.023 | 0.052 |
| 100 | 0.051 | 0.058 | 0.032 | 0.051 |
| 200 | 0.050 | 0.053 | 0.038 | 0.050 |
| 805 | 0.050 (max 0.059) | 0.051 | 0.045 | 0.049 |

At n = 50, 14 of 153 soft pairs had a false positive rate whose Wilson CI lies above 0.05; at n = 805, none.

### Which effect model predicts a different comparison? (cross-pair check)

Mean absolute error in power (90th percentile in brackets), predicting pair (A, B) from pilot (A, C):

| scoring, n, direction | targets | shift | tilt | normal formula |
|---|---|---|---|---|
| soft, 100, smaller gap than pilot | 410 | 0.075 [0.184] | **0.070** [0.142] | 0.074 [0.173] |
| soft, 100, larger gap | 132 | 0.047 [0.111] | **0.040** [0.090] | 0.049 [0.114] |
| soft, 200, smaller gap | 312 | 0.097 [0.197] | **0.077** [0.164] | 0.098 [0.197] |
| soft, 200, larger gap | 70 | **0.040** [0.094] | 0.041 [0.087] | 0.042 [0.096] |
| hard, 100, smaller gap | 428 | **0.045** [0.104] | 0.059 [0.120] | 0.046 [0.106] |
| hard, 100, larger gap | 211 | 0.102 [0.180] | **0.045** [0.092] | 0.097 [0.172] |
| hard, 200, smaller gap | 355 | 0.061 [0.143] | **0.059** [0.127] | 0.062 [0.146] |
| hard, 200, larger gap | 97 | 0.071 [0.134] | **0.047** [0.088] | 0.066 [0.132] |

Signed errors: every method under-predicts power for smaller gaps (mean -0.01 to -0.09) and over-predicts it for larger gaps (+0.02 to +0.10).

### Paired vs unpaired, soft vs hard

- **Pairing.** The two models' per-instruction scores correlate (median r = 0.44 for soft scores, 0.36 for hard), because some instructions are hard for everyone. Comparing two separate win rates has (var A + var B) / var(B - A) = 1.79 times the variance of the paired comparison (median; range 1.10 to 3.51 across pairs) for soft scores, 1.56 (1.06 to 2.47) for hard ones. An unpaired analysis wastes that factor of samples.
- **Soft vs hard.** For the same power, the hard verdict needs 1.48 times as many instructions as the judge's probability (median over the 145 pairs with a gap of at least 1 point; IQR 1.38 to 1.61). The soft score needed fewer samples in 96.6% of those pairs.

### CI width for a single model

Mean half-width of the 95% CI in win-rate points:

| n | yi-large-preview (57.5%) soft / hard | Llama-3-8B (22.6%) soft / hard | llama-2-7b-chat (5.0%) soft / hard |
|---|---|---|---|
| 25 | 15.6 / 18.9 | 13.8 / 16.0 | 7.8 / 8.0 |
| 50 | 11.1 / 13.5 | 9.9 / 11.5 | 5.9 / 6.2 |
| 100 | 7.9 / 9.5 | 7.0 / 8.1 | 3.8 / 4.4 |
| 200 | 5.6 / 6.8 | 4.9 / 5.7 | 2.7 / 3.1 |
| 400 | 3.9 / 4.8 | 3.5 / 4.0 | 1.9 / 2.1 |

The `1.96 sd / sqrt(n)` formula matched the bootstrap within 3% for the two larger win rates. For the 5% model, whose scores are piled up near 0, the bootstrap was up to 13% wider (n = 50: 5.9 points against 5.3).

## What it means

1. **Most "prompt A beat prompt B" claims from a 50 to 100 item eval are unsupported unless the gap is large.** With 100 judge-scored prompts, the smallest difference detectable with 80% power is about 11 points (soft) or 14 points (hard verdicts). In this set, 19 of the 153 pairs are 2 to 5 points apart; for gaps that size the median required n is 638 prompts with soft scores and 907 with hard verdicts. Even the full 805-prompt AlpacaEval cannot reliably separate models within 2 points of each other, and the gap bins show it: none of the 9 pairs under 2 points was significant.
2. **Score with the judge's probability, not its verdict, when you can get it.** It is the same judge on the same answers, and it saves about a third of the samples (hard needs 1.48 times as many). Ask for token log-probabilities or a graded score instead of a single A/B token.
3. **Always pair.** Same prompts, per-prompt differences. Checking whether two CIs overlap throws away a factor of about 1.6 to 1.8 in sample size here.
4. **For continuous judge scores, the normal formula is good enough to plan with.** Resampled and formula MDE agree within 6% at n ≥ 100, and the sign-flip test holds its level (except for strongly skewed differences at n = 50, where it runs at about 0.06).
5. **For hard verdicts at n ≤ 100, add about 10% to the formula's MDE.** At n = 50 the formula overstates power by 6 points on average and by up to 21 points for a single pair; the resampled MDE is 12% larger at the median. This reproduces on real data what the day 8 simulation found for 0/1 scores. The cause is ties: with most differences exactly 0, only a few pairs carry information, and the test is conservative (false positive rate 0.023 at n = 50).
6. **Shifting discrete differences hides exactly that.** Shifted, the hard verdicts' false positive rate looks like a perfect 0.05 and the MDE ratio like 1.00, because every zero becomes a small non-zero difference. That is why `resampled_power` tilts discrete data by default.
7. **A pilot from a different comparison is only good to about ±5 to 10 points of power, whatever the method.** The pilot's spread is the main error: a pilot with a bigger gap has more discordant items than a smaller-gap comparison would, so power for smaller gaps is under-predicted and for bigger gaps over-predicted. Tilting helped most where the formula is worst (hard verdicts, predicting a bigger gap: error 0.045 against 0.097) and had the lowest error in 6 of 8 cells (within 0.001 of the best in a seventh), but lost for hard verdicts at n = 100 with smaller gaps (0.059 against 0.045). Practical rule: plan from a pilot of the comparison you care about, and leave a margin.

## Limitations

- **One benchmark, one judge.** AlpacaEval instructions and a GPT-4 Turbo judge. A benchmark with a different difficulty spread, or a noisier judge, will have different variances. The method transfers; the exact numbers do not.
- **The 805 instructions are treated as the population**, and each pair's observed difference as the truth. Power at n = 805 is therefore bootstrap power ("if the true gap is what we saw"), not a guarantee for a fresh set of 805 prompts.
- **Judge noise is not included.** These scores are a single judge run per answer. Re-running the judge would add variance, so real power is a little lower than shown.
- **Every comparison is against the same reference model**, which is how AlpacaEval works. A direct pairwise judgment of A vs B (no reference) would have a different variance; experiment 1 measures that judge.
- **Model choice**: the 18 models are the verified and minimal entries on the leaderboard with annotation files, not a random sample. Pairs are not independent of each other (each model is in 17 pairs), so the medians and ranges across pairs describe this set of models; they are not estimates with sampling guarantees.
- **The cross-pair check only uses pairs that share a baseline**, and its "truth" carries Monte Carlo error (1,000 datasets, standard error up to 0.016 in power).
