# Qwen3-1.7B analysis and results

A log of what we measured, what we concluded, and why. Newest entries go at the end of each section.
The work itself is planned in [qwen3-plan.md](qwen3-plan.md); the scripts are in [`python/`](../python/).

## Summary

| Model | Perplexity | GSM8K | MATH-500 | Ran out of tokens | Mean tokens |
| ----- | ---------- | ----- | -------- | ----------------- | ----------- |
| Original, 16-bit | 15.24 | 19 of 20 | 14 of 20 | 6 of 40 | 3,584 |
| 4-bit weights (GPTQ, groups of 32) | 16.15 | 17 of 20 | 15 of 20 | 6 of 40 | 3,416 |
| 4-bit weights with 8-bit scales, INT8 activations and KV cache (`w4a8`) | 16.29 | 15 of 20 | 15 of 20 | 6 of 40 | 3,580 |

Target for the quantized model: perplexity at most 16.0 (5% above the original), with no clear drop in
accuracy and no clear rise in answers that run out of tokens.

## Decisions

| Date | Decision | Reason |
| ---- | -------- | ------ |
| 2026-12-19 | Thinking mode is required | Project requirement |
| 2026-12-19 | Quantise the original model ourselves | No published checkpoint fits; see the [comparison](#published-4-bit-checkpoints) |
| 2026-12-19 | Context of 8,192 tokens, configurable | Thinking answers often exceed 4,096; see the [baseline](#baseline-original-model) |
| 2026-12-19 | 4-bit weights in groups of 32, calibrated with GPTQ | Same thinking scores as the original within noise; see [4-bit weights](#4-bit-weights) |
| 2026-12-19 | 8-bit linear group scales with one power of two per matrix | As good as the alternatives, and the simplest in hardware |
| 2026-12-19 | INT8 activations, Q, K and V with one scale per vector; provisional | Finer scales did not help, but thinking scores need a [larger test](#thinking-problems-with-int8) |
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

## 4-bit weights

2026-12-19, step 1b. Integers from -8 to 7 without offsets, with exact scales except
where noted. Activations and KV cache are still 16-bit. The original scores 15.24; the target is 16.0.

### Plain rounding

| Group size | Scale from the largest value | Scale with the least squared error |
| ---------- | ---------------------------- | ---------------------------------- |
| 32 | 19.42 | 19.65 |
| 64 | 20.59 | 19.60 |
| 128 | 20.22 | 21.53 |
| 256 | 21.63 | 28.71 |

Quantizing one part only, scale from the largest value:

| Part | Groups of 32 | Groups of 256 |
| ---- | ------------ | ------------- |
| Embedding / output | 15.75 | 16.23 |
| Layers | 18.75 | 19.89 |

- Plain rounding misses the target at every group size, and most of the loss comes from the layers.
- A smaller rounding error does not mean a better model: with groups of 256 the least-error scale has the
  lower error and a much worse perplexity. It clips the largest weights, which seem to matter most.

### Calibrated rounding (GPTQ)

Embedding rounded plainly, layers calibrated on 61,440 tokens of the original model's thinking output.

| Group size | Perplexity | Above the original |
| ---------- | ---------- | ------------------ |
| 32 | 16.15 | 5.9% |
| 64 | 16.95 | 11.2% |
| 128 | 18.02 | 18.3% |
| 256 | 19.87 | 30.4% |

- Calibration recovers most of the loss with groups of 32. It helps less as groups grow, so the larger
  groups that would simplify the hardware cost too much quality with this method.
- Calibrating the embedding as an output matrix made things worse (17.11 with groups of 32). It is also the
  input lookup table, which that calibration ignores.
- Two other settings with groups of 32 did not help: least-error scales for the embedding (16.15) and 5%
  damping (16.59).

**Method.** The calibration text is 24 maths problems from the end of the two test sets and 12 general
questions, answered by the original model. None of them is in the thinking test. Damping is 1% and the
scale of each group is chosen to minimise the error weighted by how much each input varies. The saved
integers and scales reload to the same perplexity.

### Thinking problems

Groups of 32 with GPTQ, exact scales, on the same 40 problems and settings as the baseline.

| | Original | 4-bit weights |
| - | -------- | ------------- |
| GSM8K correct | 19 of 20 | 17 of 20 |
| MATH-500 correct | 14 of 20 | 15 of 20 |
| Ran out of tokens | 6 of 40 | 6 of 40 |
| Mean tokens | 3,584 | 3,416 |

- **No clear loss: 32 of 40 against 33.** The two models gave a different verdict on three problems: the
  4-bit model lost two that the original solved, and solved one that the original did not.
- **It does not run out of tokens more often.** Five of its six unfinished problems are the ones the
  original did not finish either.
- With 40 problems this can only rule out a large drop. A loss of a few percent would not show.

### Encoding of the group scales

The same GPTQ result with its scales rounded to 8 bits afterwards. Within a matrix, the largest scale is
typically 41 times the smallest, and 225 times at worst.

| Encoding | Perplexity |
| -------- | ---------- |
| Exact | 16.15 |
| Integer 0-255, one power of two per matrix (as in the size specification) | 16.25 |
| Integer 0-255, any multiplier per matrix | 16.11 |
| 3 exponent and 5 mantissa bits | 16.22 |
| 4 exponent and 4 mantissa bits | 16.08 |

The differences are too small to rank them, so we keep the simplest: integers with a power of two per
matrix. The thinking problems were not repeated with rounded scales.

### Where this leaves the 5% limit

Perplexity is 5.9% above the original, or 6.6% with 8-bit scales, so it slightly misses the proposed 5%
limit while the thinking scores hold up. INT8 activations and KV cache will add to it. The limit should be
reviewed at the end of step 1c, together with a larger set of thinking problems. Options if quality
falls short: more calibration text, or an 8-bit embedding, which costs about 150 MB and some speed.

## INT8 activations and KV cache

2026-12-19, step 1c. On top of the 4-bit weights with 8-bit scales (16.25). Integers from -127 to 127; the
INT8 scales themselves are still exact. Rounded values: the input of all 197 matrices, and every query, key
and value vector (128 elements, one scale each) after the rotary encoding.

| INT8 applied to | Perplexity |
| --------------- | ---------- |
| Nothing | 16.25 |
| KV cache | 16.35 |
| KV cache and queries | 16.39 |
| Activations, one scale per vector | 16.14 |
| Activations, one scale per 256 values | 16.27 |
| Activations, one scale per 32 values | 16.24 |
| Everything, one scale per vector | **16.29** |
| Everything, one scale per 256 values | 16.44 |
| Everything, one scale per 32 values | 16.40 |

- **INT8 costs almost nothing in perplexity.** The differences between the activation formats are too small to rank, so
  we take the simplest: one scale per vector, as the size specification assumes.
- Checked: every matrix input has at most 255 distinct values, padded batches and cached decoding give the
  same result as a single full pass, and 4-bit activations ruin the model, as they should.

### Thinking problems with INT8

Everything in INT8 with one scale per vector (`w4a8`), on the same 40 problems and settings.

| | Original | 4-bit weights, exact scales | `w4a8` |
| - | -------- | --------------------------- | ------ |
| GSM8K correct | 19 of 20 | 17 of 20 | 15 of 20 |
| MATH-500 correct | 14 of 20 | 15 of 20 | 15 of 20 |
| Total correct | 33 of 40 | 32 of 40 | 30 of 40 |
| Ran out of tokens | 6 of 40 | 6 of 40 | 6 of 40 |
| Mean tokens | 3,584 | 3,416 | 3,580 |

- **Not settled.** Against the original, `w4a8` lost four problems and gained one. That is within chance for
  40 problems, but all four losses are in GSM8K, where the score fell at each step. A real loss is possible.
- **Which change is responsible is unknown.** `w4a8` adds both the 8-bit group scales and INT8 to the
  4-bit model, and answers are sampled, so single verdicts can flip by chance.
- It does not run out of tokens more often.
- **Next:** repeat all three models on a larger set, mostly GSM8K, before the formats are final. That also
  decides whether the 5% perplexity limit, which `w4a8` misses at 6.9%, should change.

The first 6 problems ran with code that rounded the whole KV cache again at every token; the rest round each
entry once, when it is stored, as the hardware will. Perplexity is the same with both.
