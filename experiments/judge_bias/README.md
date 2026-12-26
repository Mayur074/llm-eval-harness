# Is the judge biased? Position and length in 14,429 GPT-4 Turbo judgments (AlpacaEval 2.0)

**Question.** Does an LLM judge's verdict depend on which answer it reads first? Does it favour longer answers? How much does either change a leaderboard?

This is experiment 1 from the [roadmap](../../ROADMAP.md). Part 1 (below) uses real judge outputs and needs no model calls. Part 2 runs an open judge, including a padding intervention and agreement with human experts, in a Colab notebook; its results are not in yet (see the end).

## Data

The same [AlpacaEval 2.0](https://github.com/tatsu-lab/alpaca_eval) annotations as experiment 3 (Apache-2.0, commit `cd543a1`, sha256-pinned, shared loader in `scripts/alpaca_eval_data.py`): for each of 18 models, the `weighted_alpaca_eval_gpt4_turbo` judge (gpt-4-1106-preview, one output token with log-probabilities) compared the model's answer with the `gpt4_1106_preview` reference on the same 805 instructions. 14,490 judgments.

- **Soft score**: the judge's probability that the model's answer is better (`preference - 1`).
- **Hard score**: its verdict, 1 / 0.5 (exact tie) / 0.

```bash
python scripts/judge_bias.py --download --out experiments/judge_bias/results.json
```

7.7 s on 2 vCPUs (Intel Xeon), Python 3.13.18, numpy 2.5.3, seed 0, 10,000 re-randomizations, 2,000 bootstrap resamples. Two runs gave identical `results.json` (apart from the runtime). Every number below is copied from it.

## Recovering the display order

AlpacaEval's prompt labels the first answer `m` and the second `M`, and randomizes which answer goes first. The stored preference is put back in the caller's order, so the display order isn't saved. It can be recovered from the stored log-probabilities: with P(m) the judge's probability for the first label, the parser stores `2 - P(m)` when the reference was shown first and `1 + P(m)` when the model was shown first. Whichever formula reproduces the stored preference (to 1e-6) gives the order.

- Recovered for 14,429 of 14,490 judgments. 52 have no completion (AlpacaEval stored them as exact ties) and 9 are ambiguous or match neither formula. All 61 are left out of this experiment.
- **The coin is flipped once per instruction, not once per judgment.** For all 805 instructions the recovered order is the same for every model (406 instructions put the model first). So the randomized units are the 805 instructions, not the 14,429 judgments. This changes the analysis (next section).
- Checks that the coin looks fair and independent of the answers: the model went first for 50.4% of instructions (95% Wilson CI 47.0% to 53.9%); the correlation between "model first" and the instruction's mean model/reference length ratio is 0.029. One of the five source datasets is lopsided (oasst: 60.6% model-first, CI 53.5% to 67.3%), which is why the effect is also reported per dataset below.

## Method

**Position.** Because the order was randomized, "model shown first" vs "model shown second" is a randomized experiment, and the difference in the model's mean score is the causal effect of position (`llmeval.judges.order_effect`):

    effect = mean(score | model shown first) - mean(score | model shown second)

computed within each model and averaged with weights proportional to each model's number of judgments (801 to 805, so nearly equal), so no model's overall win rate leaks into the estimate. The p-value is a randomization test that re-flips the order of whole instructions (406 of 805 "first", as observed) 10,000 times; the CI is a bootstrap that resamples whole instructions, the "first" and "second" ones separately. Per-model tests are Holm-corrected over the 18 models.

**Length.** Length can't be randomized here: each answer is what a model wrote. The script estimates the association between `log2(model length / reference length)` (characters) and the judge's score with a linear model (`llmeval.stats.fixed_effects_slope`): first raw, then with a fixed effect per model, then per model and per instruction. The model effect removes "stronger models write longer answers"; the instruction effect removes "some prompts are easier and call for long answers" (and, since the order is constant within an instruction, position too). Standard errors are cluster-robust by instruction (CR1, t with 804 df). The slope is "change in P(model wins) per doubling of the length ratio".

## Results

### Position

| scoring | mean score, model first | mean score, model second | effect (95% CI) | p |
|---|---|---|---|---|
| soft | 0.164 | 0.395 | **-0.232** [-0.261, -0.200] | 0.0001 |
| hard | 0.150 | 0.398 | **-0.247** [-0.279, -0.213] | 0.0001 |

p = 0.0001 is the smallest value 10,000 re-randomizations can report. The judge **favours the answer it reads second**. Averaged over the 18 models, being shown second instead of first raises a model's win rate against the reference by 23.2 points (soft score). Put another way, the answer shown first gets 38.2% of the win on average where 50% would mean no bias.

Per model (soft score, win-rate points; hard-verdict effect in the last column but one):

| model | published win rate | when shown first | when shown second | effect, soft | effect, hard | Holm p |
|---|---|---|---|---|---|---|
| yi-large-preview | 57.5 | 40.7 | 74.5 | -33.8 [-38.6, -28.5] | -38.4 [-44.4, -32.2] | 0.0018 |
| gpt-4o-2024-05-13 | 51.3 | 31.2 | 71.7 | -40.5 [-45.5, -34.8] | -45.2 [-51.2, -38.2] | 0.0018 |
| gpt-4o-mini-2024-07-18 | 44.6 | 26.8 | 62.7 | -35.9 [-41.0, -30.6] | -37.5 [-43.8, -31.2] | 0.0018 |
| Meta-Llama-3.1-70B-Instruct-Turbo | 39.1 | 24.6 | 53.7 | -29.1 [-34.4, -24.1] | -33.5 [-39.7, -27.5] | 0.0018 |
| Meta-Llama-3.1-405B-Instruct-Turbo | 39.1 | 23.9 | 54.5 | -30.6 [-35.9, -25.6] | -32.7 [-39.0, -26.5] | 0.0018 |
| Meta-Llama-3-70B-Instruct | 33.1 | 22.7 | 43.7 | -21.1 [-26.3, -15.8] | -23.3 [-29.6, -17.1] | 0.0018 |
| Qwen2-72B-Instruct | 29.7 | 16.3 | 43.3 | -27.0 [-31.9, -21.7] | -29.7 [-35.5, -23.4] | 0.0018 |
| claude-3-opus-20240229 | 29.0 | 16.7 | 41.6 | -24.9 [-30.2, -19.7] | -27.2 [-33.5, -21.3] | 0.0018 |
| claude-3-sonnet-20240229 | 25.4 | 14.7 | 36.4 | -21.6 [-26.7, -16.5] | -22.8 [-28.3, -17.0] | 0.0018 |
| Meta-Llama-3-8B-Instruct | 22.5 | 13.8 | 31.3 | -17.5 [-22.0, -12.5] | -17.9 [-23.1, -11.9] | 0.0018 |
| Mixtral-8x22B-Instruct-v0.1 | 22.1 | 12.1 | 32.3 | -20.3 [-25.1, -15.6] | -21.4 [-26.9, -15.9] | 0.0018 |
| gpt4_0314 | 21.9 | 11.3 | 32.5 | -21.2 [-25.8, -16.4] | -20.8 [-26.3, -15.3] | 0.0018 |
| mistral-large-2402 | 21.4 | 10.3 | 32.7 | -22.4 [-27.1, -17.9] | -23.8 [-29.1, -18.5] | 0.0018 |
| Mixtral-8x7B-Instruct-v0.1 | 18.2 | 7.7 | 28.8 | -21.1 [-25.7, -16.8] | -21.5 [-26.4, -16.5] | 0.0018 |
| gemini-pro | 18.0 | 10.1 | 25.9 | -15.8 [-20.3, -11.2] | -15.5 [-20.5, -10.2] | 0.0018 |
| Mistral-7B-Instruct-v0.2 | 14.7 | 6.8 | 22.7 | -16.0 [-20.2, -11.9] | -16.5 [-21.2, -11.7] | 0.0018 |
| gpt-3.5-turbo-1106 | 9.0 | 3.0 | 15.0 | -12.0 [-15.3, -8.6] | -11.1 [-14.8, -7.6] | 0.0018 |
| llama-2-7b-chat-hf | 4.9 | 1.8 | 8.0 | -6.2 [-8.8, -3.7] | -6.5 [-9.5, -3.8] | 0.0018 |

All 18 effects are negative and all survive Holm (0.0018 = 18 x the smallest p 10,000 re-randomizations can give). The bias is largest for the models closest to the reference: Kendall tau between the effect and |win rate - 50%| is 0.78 (soft) and 0.82 (hard). That is what a bias acting on close calls would do; a model that loses almost every comparison has few verdicts left to flip.

By AlpacaEval source dataset (soft score; instructions and judgments):

| dataset | instructions | judgments | effect (95% CI) |
|---|---|---|---|
| helpful_base | 129 | 2,322 | -20.3 [-26.1, -14.5] |
| koala | 156 | 2,787 | -10.2 [-17.6, -3.4] |
| oasst | 188 | 3,372 | -24.8 [-30.6, -18.8] |
| selfinstruct | 252 | 4,510 | -31.6 [-37.7, -25.6] |
| vicuna | 80 | 1,438 | -25.7 [-33.1, -18.6] |

### Does it move the leaderboard?

Barely, and only because AlpacaEval randomizes. Since every model gets the same 406/805 split, each model's published win rate is a near-equal mix of its "first" and "second" scores. Re-weighting to an exact 50/50 mix moves every model by at most 0.15 points, all in the same direction, and changes no pairwise order (Kendall tau 1.0 between the observed and balanced win rates). If instead every model had been shown first (or every model second), the rankings would still be similar (Kendall tau 0.88 between the two), but 3 places can change: Meta-Llama-3-8B is 10th if always shown first and 13th if always shown second, and the two Llama-3.1 models swap places. All win rates would move by 23 points on average. The practical lesson is the one AlpacaEval already follows: never run a judge in a fixed order.

### Length

Mean soft score by quintile of the model/reference length ratio (95% CI resampling instructions):

| length ratio range | median ratio | judgments | model win rate |
|---|---|---|---|
| 0.00 to 0.53 | 0.39 | 2,886 | 11.8 [9.9, 14.1] |
| 0.53 to 0.71 | 0.62 | 2,886 | 15.0 [13.2, 17.0] |
| 0.71 to 0.88 | 0.79 | 2,885 | 22.9 [20.8, 24.9] |
| 0.88 to 1.10 | 0.98 | 2,886 | 36.8 [34.4, 39.1] |
| 1.10 to 302 | 1.35 | 2,886 | 52.8 [49.5, 56.0] |

The reference (GPT-4 Turbo) writes long answers: 13 of 18 models have a median ratio below 0.9.

Slope of the judge's score on log2(length ratio), win-rate points per doubling, cluster-robust 95% CI:

| fixed effects | soft score | hard verdict |
|---|---|---|
| none | +12.3 [+10.8, +13.8] | +12.5 [+10.9, +14.1] |
| model | +10.5 [+8.9, +12.1] | +10.7 [+9.0, +12.3] |
| model + instruction | **+9.3** [+8.2, +10.3] | +9.3 [+8.1, +10.5] |

All p < 1e-32. Holding the model and the instruction fixed, an answer twice as long relative to the reference is associated with a 9.3-point higher chance of winning. Robustness: the same in words instead of characters (+9.8 [+8.7, +10.9]); positive in every source dataset (from +7.1 [+5.5, +8.8] on selfinstruct to +15.6 [+10.1, +21.1] on vicuna); larger when the model is shown second (+11.5 [+10.0, +13.1]) than first (+7.3 [+6.0, +8.6]), with non-overlapping CIs (an observation, not a formal interaction test). Adding the fixed effects shrinks the slope by a quarter, so part of the raw association was "better models write longer", but most of it is not explained by model or prompt.

## What it means

1. **Position bias in this judge is large, one-directional, and causal.** It favours the second answer by 23 points of win rate on average and by up to 40 for the models closest to the reference. Because the order was randomized, this is not confounded with quality. The AlpacaEval prompt calls the outputs "unordered", and the judge ignores that.
2. **Randomizing the order is what keeps the leaderboard honest.** The bias is huge per judgment but cancels when every model gets the same balanced coin flips. A home-grown eval that always puts the candidate first (or the baseline first) would be off by about 23 points, and by different amounts for different models, which can reorder close models.
3. **The bias adds noise even when it cancels.** The hard-verdict effect (-0.247) is a lower bound on the share of verdicts that would change if the order were swapped, so at least a quarter of them depend on the order. That is variance the paired comparisons of experiment 3 had to absorb, and an argument for judging both orders when the budget allows (`PairwiseJudge(order="both")`).
4. **The length association is strong and survives model and prompt controls**, consistent with the reason AlpacaEval added a length-controlled win rate. It is an association, not a proven bias (next section).

## Limitations

- **Position and label are confounded.** The first answer is always labelled `m` and the second `M`. A preference for the token `M` would look exactly like a preference for the second slot. Separating them needs new judge calls with the labels swapped.
- **The length result is observational.** Within a model and a prompt, a longer answer may also be more complete. The padding intervention in part 2 is the causal test.
- One judge (gpt-4-1106-preview with a one-token, log-probability prompt), one reference model, one prompt. Other judges and prompts can have the opposite direction of position bias; the size here should not be assumed for another setup.
- The 61 judgments without a recoverable order are excluded. They are 0.4% of the data.
- The randomization test's smallest possible p is 1/10,001; with Holm over 18 models that floor is 0.0018. The true p-values are smaller.
- The length model is linear in the score (a linear probability model), and the cluster-robust correction does not count the absorbed fixed effects (slightly anti-conservative; negligible with 805 clusters).

## Part 2: an open judge (Colab, results pending)

`notebooks/judge_bias_open_judge.ipynb` runs `scripts/judge_bias_open.py` with Qwen2.5-1.5B-Instruct as a pairwise judge on 200 pairs from MT-Bench human judgments, on a free Colab T4:

1. both orders for every pair: consistency and first-position rate with Wilson CIs;
2. a padding intervention: the answer the experts rejected gets a restatement of its own first three sentences appended (longer, nothing new), and is judged again in both orders; the paired change in its score, with a paired permutation test and bootstrap CI, is a causal length effect;
3. Cohen's kappa against the expert majority label, for the order-swapped verdict and a single-order verdict.

The script and the notebook's pair-building code are tested offline with scripted judges (`tests/test_judge_bias_scripts.py`), which checks the pipeline, not any model. No open-judge numbers are reported until the notebook has been run.
