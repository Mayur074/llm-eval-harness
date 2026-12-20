# Offline faithfulness baseline on RAGTruth

**Question.** `FaithfulnessMetric(extractor="sentence", verifier="lexical")` needs no model and costs nothing. How well does it find hallucinations that people labelled, and what can it be trusted for?

This is a pilot for experiment 2 (metric vs human agreement). It sets the number the LLM verifier has to beat.

## Data

[RAGTruth](https://github.com/ParticleMedia/RAGTruth) (Niu et al., ACL 2024, MIT licence), QA task only. Questions come from MS MARCO with three retrieved passages each; six models (GPT-4, GPT-3.5, Llama-2 7B/13B/70B chat, Mistral-7B-Instruct) answered every question, and annotators marked the character spans that are unsupported by or conflict with the passages.

| split | answers | answers with a labelled hallucination |
|---|---|---|
| train | 5,034 | (used only to pick the threshold) |
| test | 900 (150 per model) | 160 (17.8%) |

The test split has 5,681 sentences, 364 of which overlap a human-labelled span. File hashes are pinned in the script, so a change upstream stops the run instead of silently changing the numbers. The data is not committed; `--download` fetches it into `data/external/` (git-ignored).

## Method

1. Split each answer into sentences with `SentenceClaimExtractor` (fragments under 2 words dropped).
2. Check each sentence against the passages with `LexicalClaimVerifier`: supported if one passage sentence, or two adjacent ones, contains at least `threshold` of the claim's content words, every number in the claim, and the same negation polarity.
3. A sentence is a human positive if any labelled span overlaps it. A flagged sentence is one the verifier did not support.
4. Answer-level score: 1 - faithfulness (share of flagged sentences). AUROC against "the answer has any labelled span", computed with the Mann-Whitney statistic, ties counted as half.
5. Threshold chosen on train by sentence-level F1 over {0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0}, then applied once to test.
6. 95% CIs: percentile bootstrap, 1,000 resamples of whole answers (sentences in one answer are not independent), seed 0.

```bash
python scripts/ragtruth_lexical_baseline.py --download --out experiments/ragtruth_lexical_baseline/results.json
```

Runs in about 110 s on 2 vCPUs (Python 3.13), most of it the train-split threshold sweep. All numbers below are copied from `results.json`.

## Results

Threshold sweep on train (sentence F1 / answer AUROC): 0.2: 0.289 / 0.634, 0.3: 0.318 / 0.653, **0.4: 0.318 / 0.660**, 0.5: 0.310 / 0.655, 0.75 (the library default): 0.263 / 0.626, 1.0: 0.221 / 0.558.

Test split at threshold 0.40:

| metric | value | 95% CI |
|---|---|---|
| sentence precision | 0.140 | 0.113 to 0.168 |
| sentence recall | 0.766 | 0.701 to 0.823 |
| sentence F1 | 0.237 | 0.197 to 0.277 |
| answer AUROC, 1 - faithfulness | 0.681 | 0.646 to 0.716 |
| answer AUROC, answer length in characters | 0.729 | 0.684 to 0.773 |

Counts: 279 true positives, 1,713 false positives, 85 false negatives. 85 of the false positives are the prompt's own refusal sentence ("Unable to answer based on given passages."), which has no support in the passages by design; excluding refusals only moves precision from 0.140 to 0.146.

Per model (test split, 150 answers each):

| model | human hallucination rate | mean faithfulness | sentences per answer | within-model AUROC |
|---|---|---|---|---|
| gpt-4-0613 | 0.007 | 0.888 | 5.25 | 0.326 (1 positive) |
| gpt-3.5-turbo-0613 | 0.033 | 0.709 | 3.60 | 0.591 (5 positives) |
| mistral-7B-instruct | 0.207 | 0.640 | 4.79 | 0.557 |
| llama-2-70b-chat | 0.233 | 0.592 | 6.99 | 0.721 |
| llama-2-13b-chat | 0.240 | 0.514 | 7.66 | 0.641 |
| llama-2-7b-chat | 0.347 | 0.450 | 9.58 | 0.514 |

## What it means

- **Not usable for flagging single answers.** Six false alarms for every real hallucination, and at the answer level it loses to answer length, a feature that never looks at the passages (0.681 vs 0.729; the CIs overlap, so "no better than length" is the safe reading, not "worse"). Within one model, where length and style are roughly fixed, AUROC is 0.51 to 0.72 for the four models with enough positives.
- **Usable for ranking systems.** Mean faithfulness orders the six models exactly as the human hallucination rates do (Spearman 1.0 over 6 models). That ordering is not the length ordering (GPT-3.5 writes the shortest answers but ranks second), so it isn't only a length effect. Six systems is a small sample: the chance of a perfect ordering by luck is 1 in 720, but the rates are also far apart, which makes ranking easy.
- **Where the false alarms come from.** I read a random sample of 25 of the 1,607 non-refusal false positives (seed 1). 7 were framing sentences with no factual content ("Based on the given passages, here is how to ..."), 3 failed only because of a citation marker such as "(Passage 2)", whose number isn't in the passage text, and the other 15 rephrase or combine passage content in words the coverage check can't match (some of those may also be unlabelled hallucinations; I didn't adjudicate). Paraphrase is what an LLM or NLI verifier is for, and that comparison runs on this same split in experiment 2.
- **Lowering the threshold helped.** The best train threshold (0.4) is well below the 0.75 default. The default was set by hand on toy examples before any real data was seen. I have kept the default at 0.75 for now, since RAGTruth QA answers are long and paraphrased compared with typical short-answer RAG, and one dataset is not enough to change it.

## Next steps

- Ignore citation markers ("(Passage 2)", "[1]") in the number check, and let the extractor drop framing sentences. Both came from reading test-split errors, so they will be tuned and checked on the train split before any new test number is reported.
- Run the LLM verifier on the same 900 answers (experiment 2).

## Limitations

- One task type (MS MARCO QA) and 2023-era models. Summaries and data-to-text, the other RAGTruth tasks, are not included.
- RAGTruth's labels include "implicit_true" spans (correct but not in the passages). They count as positives here, which matches what faithfulness measures (support by the context), not factual truth.
- Bootstrap CIs cover sampling of answers, not the threshold choice or annotator disagreement.
- No LLM verifier result yet: no API key or model weights are reachable from the build environment. That comparison is part of experiment 2.
