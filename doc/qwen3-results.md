# Qwen3-1.7B analysis and results

A log of what we measured, what we concluded, and why. Newest entries go at the end of each section.
The work itself is planned in [qwen3-plan.md](qwen3-plan.md); the scripts are in [`python/`](../python/).

## Summary

| Model | Perplexity | GSM8K | MATH-500 | Ran out of tokens | Mean tokens |
| ----- | ---------- | ----- | -------- | ----------------- | ----------- |
| Original, 16-bit | 15.24 | 19 of 20 | 14 of 20 | 6 of 40 | 3,584 |

Target for the quantized model: perplexity at most 16.0 (5% above the original), with no clear drop in
accuracy and no clear rise in answers that run out of tokens.

## Decisions

| Date | Decision | Reason |
| ---- | -------- | ------ |
| 2026-12-19 | Thinking mode is required | Project requirement |
| 2026-12-19 | Quantise the original model ourselves | No published checkpoint fits; see the [comparison](#published-4-bit-checkpoints) |
| 2026-12-19 | Context of 8,192 tokens, configurable | Thinking answers often exceed 4,096; see the [baseline](#baseline-original-model) |
| 2026-12-19 | Judge quality on thinking problems as well as perplexity | Small errors can build up over long reasoning |

## Published 4-bit checkpoints

2026-12-19. Based on the published configurations, model cards and, for EdgeRazor, its quantizer source
and ten weight rows sampled from five matrices. None of these models was run.

| Checkpoint | Weights | Activations and KV cache | Verdict |
| ---------- | ------- | ------------------------ | ------- |
| [mlx-community 4bit-AWQ](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-AWQ) | 4-bit with an offset per group; groups of 64, embedding 32; 987 MB | Not defined | Offsets need an extra correction term per group; no published scores |
| [RedHatAI w4a16](https://huggingface.co/RedHatAI/Qwen3-1.7B-quantized.w4a16) | 4-bit GPTQ with offsets, groups of 64; embedding not quantized; 2.0 GB | Not defined | Embedding too large |
| [EdgeRazor 4bit](https://huggingface.co/zhangsq-nju/Qwen3-1.7B-EdgeRazor-4bit) | -7 to 7, no offsets, groups of 256, embedding included | INT8, one scale per 256 activations and per 128-element K or V vector | Closest to our formats, but trained without thinking mode |

EdgeRazor's authors report an average of 58.57 with INT8 activations and cache, against 58.64 for the
original. That average hides a gain of 14 points on one test (Ethics) and a loss of about 1 point over
the others; instruction following fell from 67.1 to 60.3 and coding from 67.1 to 59.2.

**What we took from it:** its INT8 scaling rules are our starting point for step 1c. Using the same group
size for weights and activations means one combined scale per group in hardware.

## Baseline: original model

2026-12-19, step 1a.

| Thinking problems | Correct | Ran out of tokens | Mean tokens | Longest |
| ----------------- | ------- | ----------------- | ----------- | ------- |
| GSM8K | 19 of 20 | 0 | 2,352 | 6,349 |
| MATH-500 | 14 of 20 | 6 | 4,816 | 8,091 |

- **Perplexity:** 15.24.
- **16-bit is accurate enough for testing.** Against float32 on a 19-token prompt, the top token agrees at
  every position, and the mean KL divergence is 0.0018.
- **One shared embedding is enough.** The checkpoint stores the embedding and the output matrix
  separately, but they are identical.

### Findings

- **4,096 tokens would have been too few.** Two of the 20 easier problems needed more.
- **On MATH-500, every finished answer was correct.** All six misses hit the 8,192-token limit. Judging
  by the text, two were close to finishing, one was repeating the same line, and three kept going back
  over their own steps.
- **8,192 tokens is tight for hard problems,** so the RTL should allow 16,384. That still fits in 2 GB
  (1.87 GB), at an estimated 5.4 tokens/s when full.
- **Answers will be slow on the FPGA.** At the estimated 7 to 11 tokens/s, an average MATH-500 answer
  takes about 8 minutes.

### Method

- Model: `Qwen/Qwen3-1.7B`, revision `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`, in BF16 on an
  RTX 4060 Laptop (8 GB); PyTorch 2.16.0, Transformers 5.27.1.
- Perplexity: WikiText-2 raw test set, 40 separate windows of 2,048 tokens (81,880 predictions).
- Thinking problems: the first 20 of each test set whose answer is an integer. Temperature 0.6,
  top-p 0.95, top-k 20, one attempt each, 8,192 tokens including the prompt. An answer counts only if
  the model finishes and gives it in `\boxed{}`.
- GSM8K ran in batches of 4 and MATH-500 in batches of 3, because 4 long answers do not fit in 8 GB. The
  seeding also changed in between, so a rerun will not reproduce the GSM8K answers exactly.

**How far to trust this:** 20 problems per set is a quick check. A difference of one or two answers
means nothing, and the final formats need a larger set.
