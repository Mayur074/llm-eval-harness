# Do the metrics agree with people? (SummEval expert ratings)

**Question.** Which of the harness's metrics track expert judgments of summary quality, and by how much? Is any cheap offline metric a good enough stand-in for an LLM judge? Three follow-ups that decide how to read the numbers: does a metric beat a trivial control (summary length, or how much of the summary was copied from the source), how much does averaging 20 judge samples buy over one, and how wide are the intervals once you account for having only 16 systems?

This is experiment 2 from the [roadmap](../../ROADMAP.md). It needs no model calls: the LLM judge column uses the GPT-4 outputs that G-Eval published.

## Data

[SummEval](https://github.com/Yale-LILY/SummEval) (Fabbri et al., 2021) as distributed in the [G-Eval repository](https://github.com/nlpyang/geval), pinned to commit `6f84404` and checked by sha256. 16 summarization systems (extractive and abstractive, 2017 to 2019 era) each summarised the same 100 CNN/DailyMail articles, giving 1,600 summaries. Each summary has expert ratings from 1 to 5 (mean of 3 experts) on four dimensions: **coherence** (well structured), **consistency** (no facts that the article doesn't support), **fluency** (well-formed sentences) and **relevance** (picks the important content). The G-Eval copy has one reference summary per article.

**Judge.** For every summary and dimension, G-Eval's repository holds 20 sampled GPT-4 scores (G-Eval prompts, 2023, which model snapshot is not stated in the repo). `judge_mean20` is their mean, G-Eval's own score. `judge_single` is the first sample alone, which is what one judge call at nonzero temperature gives you. Of 128,000 samples, 166 have no leading number (159 for consistency, 7 for fluency, 0 for the others). They are left out of the mean; G-Eval's script counts them as 0. Every summary has at least one parseable sample, and the human ratings in the judge files match `summeval.json` on all 6,400 checks.

**Metrics**, all computed by the harness's own metric classes on the same 1,600 summaries:

| name | what it compares |
|---|---|
| `rouge_1`, `rouge_2`, `rouge_l`, `bleu`, `f1` | summary vs the reference |
| `embedding_hashing` | summary vs the reference, `EmbeddingSimilarityMetric(embedder="hashing")`, character n-gram hashing. Not a neural encoder: Hugging Face is not reachable from the environment that ran this |
| `faithfulness_lexical` | summary vs the **source article**: `faithfulness` with the sentence extractor and lexical verifier from day 7 |
| `length_words` | control: number of words in the summary |
| `source_bigram_overlap` | control: share of the summary's word bigrams that appear in the article (1.0 = fully copied) |

```bash
python scripts/summeval_correlation.py --download --out experiments/summeval_metric_correlation/results.json
```

138.5 s on 2 vCPUs (Intel Xeon 2.10 GHz), Python 3.13.18, numpy 2.5.3, seed 0, 1,000 bootstrap resamples and 2,000 permutations per comparison. Two runs gave identical results. Every number below is copied from `results.json`.

## Method

All the statistics are in `llmeval.stats.correlation` (new today), following Deutsch et al. (2021), "A Statistical Analysis of Summarization Evaluation Metrics using Resampling Methods".

- **Summary level**: for each article, Kendall's tau-b between metric and human across the 16 summaries, averaged over articles. This is the number G-Eval and SummEval report, and the one that matters for "which of these outputs is better?" Articles where the human score is the same for all 16 summaries have no correlation and are skipped (4 for consistency, 2 for fluency, 0 otherwise), as in G-Eval's script.
- **System level**: Kendall's tau between the 16 system means. This is the number that matters for "which system is better?"
- **Intervals**: percentile bootstrap that resamples **both** systems and articles, so the interval covers the question "would this hold for other systems and other articles". For contrast, also an interval that resamples articles only, with the 16 systems held fixed.
- **Comparing two metrics**: a paired permutation test. Each metric is standardised over the grid, then for every summary the two metrics' scores are swapped with probability 1/2. Under the null hypothesis that both metrics agree equally well with people, the labels are exchangeable. p-values are Holm-adjusted within each dimension (12 tests at summary level, 2 at system level). Each difference also gets both bootstrap intervals.

**Checking the test.** On simulated grids where two metrics are equally good by construction (16 systems with a system effect, 100 inputs, 1,000 replications, 200 permutations each), the test rejected at alpha 0.05 in 4.4% of replications at summary level and 2.9% at system level. That is valid and slightly conservative. A quicker run with 200 replications per setting gave 3.0% to 7.0% across the other swap units (systems, inputs), consistent with 5% at that sample size. The implementation matches scipy's `kendalltau`, `spearmanr` and `pearsonr` to 1e-12 on tied data (`tests/test_correlation.py`).

## Results

### Reproduction check

My summary-level Spearman for G-Eval's judge, computed from their published outputs, against their paper (Table 1):

| | coherence | consistency | fluency | relevance |
|---|---|---|---|---|
| G-Eval-4, this script | 0.571 | 0.500 | 0.507 | 0.564 |
| G-Eval-4, paper | 0.582 | 0.507 | 0.455 | 0.547 |
| ROUGE-1, this script | 0.114 | 0.151 | 0.111 | 0.250 |
| ROUGE-1, paper | 0.167 | 0.160 | 0.115 | 0.326 |

The judge matches within 0.02 on three dimensions. Fluency is 0.05 higher here. It is not the parsing rule: scoring the 7 unparseable fluency samples as 0, as G-Eval's script does, gives 0.506 (consistency: 0.501). I don't know which outputs the paper's row was computed from. My ROUGE is lower on relevance (0.250 vs 0.326) and coherence. The likely cause is references: the paper follows SummEval, which has 11 references per article, while the G-Eval file has one. That is a guess I could not check from here. So the ROUGE rows below are "ROUGE against one reference".

### How well each metric tracks people

Summary-level Kendall tau, 95% CI resampling systems and articles:

| metric | coherence | consistency | fluency | relevance |
|---|---|---|---|---|
| rouge_1 | 0.086 [-0.006, 0.173] | 0.128 [-0.037, 0.287] | 0.092 [-0.024, 0.205] | **0.192** [0.091, 0.285] |
| rouge_2 | 0.071 [-0.016, 0.154] | 0.141 [-0.001, 0.298] | 0.091 [-0.005, 0.184] | 0.138 [0.036, 0.229] |
| rouge_l | **0.105** [0.011, 0.195] | 0.105 [-0.052, 0.255] | 0.092 [-0.028, 0.196] | 0.146 [0.035, 0.243] |
| bleu | 0.031 [-0.086, 0.155] | 0.046 [-0.096, 0.166] | 0.043 [-0.042, 0.130] | 0.103 [-0.005, 0.203] |
| f1 | 0.079 [-0.015, 0.161] | 0.123 [-0.037, 0.285] | 0.092 [-0.021, 0.203] | 0.180 [0.077, 0.283] |
| embedding_hashing | 0.041 [-0.051, 0.126] | 0.118 [-0.043, 0.286] | 0.078 [-0.040, 0.202] | 0.169 [0.058, 0.280] |
| faithfulness_lexical | 0.068 [-0.085, 0.227] | **0.382** [0.100, 0.594] | **0.314** [0.103, 0.463] | 0.112 [-0.082, 0.268] |
| *length_words* | -0.003 [-0.165, 0.164] | 0.057 [-0.084, 0.214] | -0.021 [-0.165, 0.122] | 0.103 [-0.040, 0.242] |
| *source_bigram_overlap* | 0.167 [-0.037, 0.392] | 0.351 [0.180, 0.505] | 0.261 [0.075, 0.406] | 0.134 [-0.072, 0.318] |
| judge_single (1 GPT-4 sample) | 0.425 [0.294, 0.540] | 0.426 [0.294, 0.558] | 0.484 [0.330, 0.623] | 0.425 [0.327, 0.506] |
| judge_mean20 (G-Eval) | 0.463 [0.322, 0.587] | 0.418 [0.308, 0.546] | 0.457 [0.287, 0.588] | 0.453 [0.363, 0.528] |

Bold: the best non-judge metric on each dimension (excluding the two controls).

### Key comparisons

Differences in summary-level Kendall tau (B minus A), with the permutation p-value (Holm-adjusted), the CI resampling articles only (systems fixed, the question the permutation test answers) and the CI resampling both:

| dimension | B vs A | difference | Holm p | CI, systems fixed | CI, systems resampled |
|---|---|---|---|---|---|
| coherence | judge_mean20 vs rouge_l | +0.357 | 0.006 | [0.306, 0.412] | [0.216, 0.499] |
| relevance | judge_mean20 vs rouge_1 | +0.261 | 0.006 | [0.210, 0.313] | [0.157, 0.370] |
| fluency | judge_mean20 vs faithfulness_lexical | +0.143 | 0.006 | [0.067, 0.219] | [-0.033, 0.315] |
| consistency | judge_mean20 vs faithfulness_lexical | +0.036 | 0.78 | [-0.026, 0.103] | [-0.172, 0.294] |
| consistency | faithfulness_lexical vs source_bigram_overlap | +0.031 | 0.78 | [-0.029, 0.089] | [-0.150, 0.206] |
| consistency | judge_mean20 vs source_bigram_overlap | +0.068 | 0.006 | [0.034, 0.104] | [-0.020, 0.194] |
| coherence | faithfulness_lexical vs source_bigram_overlap | -0.099 | 0.006 | [-0.149, -0.052] | [-0.251, 0.053] |
| coherence | rouge_l vs length_words | +0.109 | 0.008 | [0.031, 0.186] | [-0.130, 0.333] |
| relevance | rouge_1 vs length_words | +0.089 | 0.050 | [0.022, 0.155] | [-0.105, 0.274] |
| relevance | bleu vs length_words | +0.000 | 1.0 | [-0.071, 0.073] | [-0.217, 0.210] |
| coherence | judge_mean20 vs judge_single | +0.038 | 0.043 | [0.014, 0.062] | [-0.007, 0.088] |
| relevance | judge_mean20 vs judge_single | +0.028 | 0.19 | [0.001, 0.055] | [-0.019, 0.082] |
| consistency | judge_mean20 vs judge_single | -0.008 | 0.84 | [-0.026, 0.011] | [-0.045, 0.039] |
| fluency | judge_mean20 vs judge_single | -0.028 | 0.13 | [-0.059, 0.003] | [-0.094, 0.025] |

Every other test is in `results.json` (`summary_level_tests`, `system_level_tests`).

### System level (16 systems)

Kendall tau between system means, 95% CI resampling both:

| metric | coherence | consistency | fluency | relevance |
|---|---|---|---|---|
| best reference-based metric (by summary level) | rouge_l 0.200 [-0.290, 0.625] | rouge_2 0.067 [-0.455, 0.560] | rouge_1 0.377 [-0.248, 0.687] | rouge_1 0.467 [-0.127, 0.807] |
| faithfulness_lexical | 0.133 [-0.298, 0.597] | 0.467 [0.018, 0.780] | 0.293 [-0.250, 0.724] | 0.300 [-0.239, 0.743] |
| judge_mean20 | 0.733 [0.369, 0.982] | 0.583 [0.196, 0.874] | 0.778 [0.396, 0.913] | 0.883 [0.617, 0.982] |

The median width of a system-level Kendall CI across all 44 metric-dimension cells is 0.93. Only the two judge columns have system-level intervals that exclude 0 on all four dimensions. Among the offline metrics, `faithfulness_lexical` (consistency) and `embedding_hashing` (relevance) exclude 0 on one dimension each, and no other does on any.

## What it means

1. **For ranking individual outputs, reference overlap metrics barely track people.** ROUGE, BLEU, token F1 and hashing similarity reach summary-level Kendall 0.03 to 0.19. The best case is ROUGE-1 on relevance (0.192). The GPT-4 judge is at 0.42 to 0.48 on every dimension and beats the best overlap metric by 0.26 (relevance) and 0.36 (coherence) Kendall. Those gaps hold under both kinds of resampling.

2. **Several overlap metrics are hard to tell apart from counting words.** With the 16 systems fixed, ROUGE-1/2/L and F1 beat summary length by 0.07 to 0.11 on coherence and fluency (Holm p ≤ 0.04). Not one of those differences has a CI that excludes 0 once systems are resampled. BLEU never beats length: on relevance the difference is 0.000.

3. **The offline faithfulness check looks almost as good as GPT-4 on consistency, but it is measuring copying.** `faithfulness_lexical` reaches 0.382 on consistency, and the judge's lead over it (0.036) is not significant (Holm p = 0.78). But the plain share of copied bigrams reaches 0.351, and the faithfulness check's lead over that is not significant either (0.031, Holm p = 0.78). Within an article, the two have a Kendall of 0.45 with each other (averaged over the 100 articles). SummEval's consistent summaries are mostly the extractive ones. So a lexical check that rewards copied sentences tracks consistency here without showing that it can catch an invented fact in an abstractive summary. The same confound gives it 0.314 on fluency: copied sentences are fluent sentences. The judge is the only metric that clearly beats copying on consistency (+0.068, CI with systems fixed [0.034, 0.104]), and the margin is small. The RAGTruth result from day 7, where the same check was tested on answers that do paraphrase, is the better guide to its real ability.

4. **Twenty judge samples buy little over one at summary level.** The mean of 20 beats a single sample by 0.038 Kendall on coherence (Holm p = 0.043) and 0.028 on relevance (not significant after Holm). On consistency and fluency the single sample is slightly ahead (not significant). Spearman favours the mean more clearly, for example 0.571 against 0.491 on coherence. A single integer score from 1 to 5 makes many ties within an article, and tau-b discounts ties while Spearman on tied ranks loses resolution. The practical reading: averaging buys resolution between close outputs at 20 times the cost, and on these data the gain is between 0 and 0.04 Kendall.

5. **Resampling systems is not a detail.** Holding the 16 systems fixed makes summary-level intervals 2.9 times narrower (median ratio over 44 cells, range 1.9 to 5.4). Many "significant" differences between metrics hold only for these particular systems. At system level, 16 systems give intervals nearly a full unit of Kendall tau wide. Results like "metric X has system-level tau 0.47" on SummEval should be read with that in mind.

**Recommendation for this harness.** To rank individual outputs on open-ended text, use the judge (`metrics: [judge]`). ROUGE and similar are fine as smoke tests for regressions but not as quality measures. To rank systems with an offline metric, expect little: none of the offline metrics has a system-level CI that excludes 0 on more than one dimension. Before trusting `faithfulness_lexical` as a consistency score on a new task, check it against the copying rate, as done here.

## Limitations

- **Old systems.** The 16 systems date from 2017 to 2019. Their errors (repetition, garbled sentences, copying) differ from those of current LLMs, whose summaries are fluent and mostly abstractive. Correlations with a modern system pool could be quite different, and probably lower for anything lexical.
- **One reference per article.** That makes the reference-based metrics weaker than in SummEval's own 11-reference setup (see the reproduction check).
- **No neural metrics yet.** The embedding column uses the offline hashing embedder because Hugging Face is blocked from the environment this ran in. A sentence encoder (all-MiniLM-L6-v2), BERTScore and a small open judge (Qwen2.5) are left for the Colab notebook planned with experiment 1. The script takes their scores as extra columns once they exist.
- **The judge is someone else's run.** GPT-4 outputs from 2023, G-Eval prompts, not this harness's `PointwiseJudge`. They show what a strong judge achieves on these data, not how the harness's judge prompts perform.
- **Human ratings are averages of 3 experts**, so the ceiling for any metric is below 1. Inter-annotator agreement is not in the G-Eval file, so I can't report that ceiling.
- **Permutation test assumption.** Swapping standardised scores treats the two metrics as exchangeable under the null. For rank correlations this is close but not exact, because standardising doesn't make two metrics' distributions identical. The null simulation above is the check on it.
