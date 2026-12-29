# Qwen3-1.7B analysis and results

A log of what we measured, what we concluded, and why. Newest entries go at the end of each section.
The work itself is planned in [qwen3-plan.md](qwen3-plan.md); the scripts are in [`python/`](../python/).

## Summary

| Model | Perplexity | GSM8K | MATH-500 | Ran out of tokens | Mean tokens |
| ----- | ---------- | ----- | -------- | ----------------- | ----------- |
| Original, 16-bit | 15.24 | 19 of 20 | 14 of 20 | 6 of 40 | 3,584 |
| 4-bit weights (GPTQ, groups of 32) | 16.15 | 17 of 20 | 15 of 20 | 6 of 40 | 3,416 |
| 4-bit weights with 8-bit scales, INT8 activations and KV cache (`w4a8`) | 16.29 | 15 of 20 | 15 of 20 | 6 of 40 | 3,580 |
| The same in exact integer arithmetic | 16.25 | Not run | Not run | - | - |

These are the first 40 problems. On [140 problems](#larger-thinking-test) the three models score 120, 121 and 118.

Target for the quantized model: perplexity at most 16.46 (8% above the original; 5% until 2026-12-20), with no clear drop in
accuracy and no clear rise in answers that run out of tokens.

## Decisions

| Date | Decision | Reason |
| ---- | -------- | ------ |
| 2026-12-19 | Thinking mode is required | Project requirement |
| 2026-12-19 | Quantise the original model ourselves | No published checkpoint fits; see the [comparison](#published-4-bit-checkpoints) |
| 2026-12-19 | Context of 8,192 tokens, configurable | Thinking answers often exceed 4,096; see the [baseline](#baseline-original-model) |
| 2026-12-19 | 4-bit weights in groups of 32, calibrated with GPTQ | Same thinking scores as the original within noise; see [4-bit weights](#4-bit-weights) |
| 2026-12-19 | 8-bit linear group scales with one power of two per matrix | As good as the alternatives, and the simplest in hardware |
| 2026-12-19 | INT8 activations, Q, K and V with one scale per vector; final since 2026-12-20 | Finer scales did not help, and 140 thinking problems show [no measurable loss](#larger-thinking-test) |
| 2026-12-20 | Perplexity limit raised from 5% to 8% above the original | `w4a8` is at 6.9% without a visible effect on answers; the rest is for the rounding of step 1d |
| 2026-12-19 | Prototype on the AMD Kria KV260 instead of a Virtex-7 board | Cheaper, more memory bandwidth, no PC needed; see [board choice](#board-choice) |
| 2026-12-20 | Use the AMD Kria KR260 instead of the KV260 | Same FPGA and memory, but in stock; see [change to the KR260](#change-to-the-kr260) |
| 2026-12-20 | Integer arithmetic fixed as in [qwen3-numerics.md](qwen3-numerics.md) | No measurable loss; see [integer arithmetic](#integer-arithmetic) |
| 2026-12-20 | ARM software first, then four positions per pass, then the generation loop in hardware | The software is needed to test the board; sharing reads brings the speed; see the [next steps](qwen3-plan.md#next-steps-after-the-complete-chip) |
| 2026-12-20 | Hardware and its interface in Haskell, software for the ARM processor in Python, simulation in C++ | Each language where it fits best; the registers and the memory layout are defined only once, in Haskell |
| 2026-12-20 | Two products per DSP slice in the engine | Four positions take fewer LUTs than one did before; see [four positions per pass](#four-positions-per-pass) |
| 2026-12-20 | Remove the Llama 2 design | Qwen3 does not use any of it; it is kept under the tag `llama2-final` |
| 2026-12-19 | Judge quality on thinking problems as well as perplexity | Small errors can build up over long reasoning |
| 2026-12-21 | Keep the chip writing on its own on the branch `chip-writing`, out of `main` | Without guessing it is about 1.7 times slower; see [writing on its own](#writing-on-its-own-kept-aside) |
| 2026-12-21 | No guessing in hardware, ever | Guessing stays in the Python software, where the chip already gives it what it needs |
| 2026-12-29 | Split products that are too wide for one DSP slice by hand, and stop the build if Vivado still loses a register | Vivado 2025.2 built some of them wrongly without a warning; see the [first run on a real board](#first-run-on-a-real-board) |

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

### Larger thinking test

2026-12-20. 100 more GSM8K problems for each model (`make overnight`), same settings.

| Correct | Original | 4-bit weights | `w4a8` |
| ------- | -------- | ------------- | ------ |
| 100 new GSM8K problems | 87 | 89 | 88 |
| First 20 GSM8K problems | 19 | 17 | 15 |
| 20 MATH-500 problems | 14 | 15 | 15 |
| **All 140** | **120** | **121** | **118** |
| Ran out of tokens, all 140 | 10 | 12 | 9 |
| Mean tokens, all 140 | 2,818 | 2,785 | 2,786 |

- **No measurable loss.** The drop on the first 20 problems did not repeat. Over all 140, `w4a8` lost 8
  problems against the original and gained 6; equally good models would differ at least that much about 79% of
  the time.
- **What it rules out:** the difference is -1.4 points, with a 95% range of about -7 to +4. A loss of more than
  about 7 points is unlikely; a loss of a few points is still possible.
- It does not run out of tokens more often, and answers are equally long.
- Perplexity is still 6.9% above the original, over the proposed 5% limit, without a visible effect on answers.
- Not tested: general conversation, code, other languages.

## Exact integer model

Step 1d, started 2026-12-20.

### Range of every value

`make ranges`: `w4a8` on five texts of 8,192 tokens each (encyclopedia, GSM8K and MATH-500 thinking, Haskell code,
and one token repeated). Every layer and position is included.

| Value | Largest seen | Format and limit | Margin |
| ----- | ------------ | ---------------- | ------ |
| Hidden state | 14,720 | `SFixed 16 16`, 32,768 | 2.2× |
| SiLU(gate) × up | 17,790 | `SFixed 16 16`, 32,768 | 1.8× |
| W2 (down) output | 14,590 | `SFixed 16 16`, 32,768 | 2.2× |
| Other projection results, norm outputs | 800 | `SFixed 16 16`, 32,768 | 41× |
| SiLU(gate) | 162 | `SFixed 8 8`, 128 | **Too small** |
| Attention score | 62 | `SFixed 16 16`, 32,768 | 529× |
| Logit | 65 | `SFixed 8 8`, 128 | 2.0× |
| Norm weight | 153 | `SFixed 12 20`, 2,048 | 13× |

- **SiLU(gate) moves to 18 bits,** `SFixed 10 8`, with a limit of 512. Block RAM is 18 bits wide, so this costs
  nothing. The clipping itself was rare (164 values in 40 windows) and had no visible effect on perplexity:
  16.29 exact, 16.32 with 16 bits, 16.33 with 18 bits.
- **The largest hidden states all come from the very first token.** In layer 2 its FFN writes a value near
  14,600, which stays until the last layer. The other tokens are far smaller.
- **Quiet vectors keep enough precision.** The smallest hidden-state vector peaks at 0.065, which is still over
  4,000 steps of the 16-bit fraction.
- The projection sums need no check here: their widths are for the worst possible input.
- The margins hold for these texts only. Overflow must still saturate and raise a flag in simulation.

### Integer arithmetic

2026-12-20. [`python/integer.py`](../python/integer.py) computes the whole model in integers, with lookup tables for
1/√x, SiLU and the exponential. The arithmetic is specified in [qwen3-numerics.md](qwen3-numerics.md).

| Model | Perplexity, 40 windows |
| ----- | ---------------------- |
| Original | 15.24 |
| `w4a8`, simulated in floating point | 16.29 |
| Integer model | **16.25** (6.6% above the original) |

No value saturated. Next-token probabilities on 2,048 tokens (half encyclopedia, half thinking), as KL divergence:

| Compared | KL | Same top token |
| -------- | -- | -------------- |
| Original and 4-bit weights | 0.106 | 89.4% |
| 4-bit weights, and INT8 with all other steps exact | 0.048 | 93.5% |
| 4-bit weights, and the full integer model | 0.053 | 94.2% |
| INT8 with all other steps exact, and any single step in integers | 0.043 to 0.048 | 92.5% to 93.8% |

- **The integer steps add nothing measurable.** Any small change moves the probabilities by about the same KL of
  0.04 to 0.05, because it changes how the INT8 values round. That is the noise of INT8 itself.
- **Full contexts hold up.** On 8,192 tokens, perplexity is 1.461 against 1.457 for thinking text and 5.04 against 4.93
  for code (1,024 positions each). Variants that should be equal differ by up to 2.5% on such short texts.
- **Cheaper settings also pass:** exponentials in 12 bits or 6-bit K and V scale mantissas show no visible loss. We keep 18
  and 11 bits because they fit the DSP slices and the 16-bit scale word anyway.
- **Checked:** the fast matrix product equals plain 64-bit arithmetic, processing with a KV cache gives identical
  logits, and a second implementation in plain Python integers, written from the document, reproduces all test vectors.
- **Not tested:** the thinking problems with the integer model itself, which is too slow to generate long answers.

### Thinking problems on the exact integer model

2026-12-21, **prepared, not run yet**. The 118 of 140 were measured on `w4a8`, a close approximation of the chip's
arithmetic. `make thinking-integer` runs the same 140 problems on the exact integer model, in sessions of 9 hours
(`HOURS=`) that continue where the last one stopped.

- **Time:** 0.20 s per token at the start of an answer, 0.24 s at 2,800 tokens and 0.33 s at 8,000. If the answers are as
  long as those of `w4a8` (390,000 tokens), about 25 hours. The integer model as first written would take about 46.
- **Same numbers:** the faster version gives logits identical to `integer.py`, up to position 8,192
  (`make check-thinking-integer`).
- **Stopping changes nothing:** an answer written in three sessions is the same as one written without a break.

## Shared engine

2026-12-20, phase 2. Clash code in [`haskell/src/OpenLLM/Engine`](../haskell/src/OpenLLM/Engine).
One position per pass, 256 multipliers of 5 × 8 bits, with its vector memory and output scaling. Placed and routed
alone for the KR260 with Vivado 2025.2 (`make synth-blocks`).

| | Measured | Estimate | KR260 | Share |
| - | -------- | -------- | ----- | ----- |
| Clock | 300 MHz met, 0.13 ns to spare | 240 MHz needed | | |
| LUTs | 14,257 | 18,000 | 117,120 | 12% |
| Registers | 9,883 | - | 234,240 | 4% |
| DSPs | 10 | 10 | 1,248 | 1% |
| Block RAMs | 15 | 0 | 144 | 10% |

- **Bit-exact:** it reproduces the matrix rows of the Python model, for rows of 2,048 and 6,144 columns. Random tests
  cover two positions, consecutive rows, gaps between beats, the largest possible sums, and K vectors with two query
  heads.
- **One beat per cycle in both modes,** with no pause between rows. Results follow 11 cycles after the last beat, and
  8 more for scaling.
- **Timing will get harder** in the complete design: a block placed alone has the whole chip to itself. The margin over
  240 MHz is 25%.
- **Four positions need DSPs.** Four copies in LUTs would take about half the chip. With two products per DSP, the
  engine would need about 512 DSPs instead, next to 512 for the V accumulation unit, of 1,248.

### INT8 converter and V accumulation unit

2026-12-20, phase 2. Each placed and routed alone for the KR260 (`make synth-blocks`).

| | INT8 converter | V accumulation unit |
| - | -------------- | ------------------- |
| Clock | 300 MHz met, 0.06 ns to spare | 300 MHz met, 0.07 ns to spare |
| LUTs | 1,547 | 3,245 (estimate 4,000) |
| Registers | 1,363 | 9,908 |
| DSPs | 8 | 134 (estimate 128) |
| Memory | 2 UltraRAMs | None |

- **Bit-exact:** both reproduce the Python model's test vectors. Random tests compare them with a separate reference
  in plain integers, written from [qwen3-numerics.md](qwen3-numerics.md). Two faults added on purpose were both caught.
- **INT8 converter:** takes 4 values per cycle and stores the vector, because the scale depends on its largest value.
  It then delivers 4 values per cycle, after about 50 cycles for two divisions.
- **V accumulation unit:** takes one beat per cycle for two query heads, and needs about 200 cycles after the last one
  to deliver 128 results each.
- **The swap trick:** each DSP alternates two sums, one for each half of the vector. Reading both through a selector
  cost 6,600 LUTs; adding zero once swaps them for free.
- **Waiting time:** if nothing overlaps, the converter adds about 0.7 ms per token and the V unit 0.2 ms, of 60 ms.

### Attention head

2026-12-20, phase 2. The complete path from Q, K and V to the result, for the two query heads that share a K and V
head: engine, scores, exponentials and V accumulation unit. Placed and routed alone for the KR260.

| | Complete head | Share of the KR260 |
| - | ------------ | ------------------ |
| Clock | 300 MHz met, 0.09 ns to spare | |
| LUTs | 17,500 | 15% |
| Registers | 19,210 | 8% |
| DSPs | 149, of which 134 in the V accumulation unit | 12% |
| Memory | 1 block RAM, 2 UltraRAMs | 1%, 3% |

The engine in this measurement only multiplies K by Q, so the figures cannot be subtracted from those of the full
engine.

- **Bit-exact:** it reproduces two query heads of the Python model on a real text. Random tests compare one to three
  consecutive heads, with gaps, with the reference in plain integers, and one test fills all 8,192 positions.
- **Deliberate faults:** all four were caught. One, a maximum that restarts a cycle early, was caught only by the
  random tests.
- **One unit for both heads:** a position takes two beats, so one multiplier chain and one exponential unit serve
  both query heads in turn.
- **Waiting time:** V can start about 25 cycles after the last K beat, when the largest score is known. That is about
  0.02 ms per token over all 224 K and V heads.
- **Score memory:** as one memory of 8,192 scores, Vivado chained 14 block RAMs and reached only 282 MHz. Two banks of
  4,096 fit one UltraRAM each.

### Vector unit

2026-12-20, phase 2. One unit with four lanes for all element-wise work of a layer: RMSNorm, SiLU with the gated
product, the rotary encoding and the residual addition. Placed and routed alone for the KR260.

| | Measured | Estimate |
| - | ------- | -------- |
| Clock | 300 MHz met, 0.24 ns to spare | 240 MHz needed |
| LUTs | 3,239 | 12,000 |
| Registers | 4,146 | - |
| DSPs | 29 | 60 |
| Block RAMs | 2.5 | 4 |

- **Bit-exact:** it reproduces the normalised vectors, SiLU values and rotated vectors of the Python model. Random
  sequences of all operations, with and without gaps, match the reference in plain integers, as does the largest
  possible vector of 2,048 elements. All four faults added on purpose were caught.
- **Shared multipliers:** each lane has a 32 × 19 and a 32 × 32 multiplier, used by every operation in turn.
  Operations can follow each other without pauses, four elements per cycle, with results after 18 cycles.
- **RMSNorm takes two passes:** the first adds up the squares, the second multiplies. The second can start 29 cycles
  after the first ends. Over the 729 normalised vectors of a token that is about 0.09 ms if nothing overlaps.
- **Leading zeros:** counting them over 64 bits in one cycle limited the first version to 154 MHz. Counting within
  each byte first, over two cycles, solved it.

### Complete layer

2026-12-20, phase 2. All blocks connected, with a controller that runs a program of about 30 steps on one engine, one
attention unit, one vector unit and one INT8 converter. Code in
[`haskell/src/OpenLLM/Transformer`](../haskell/src/OpenLLM/Transformer).

| | Complete layer unit | Share of the KR260 |
| - | ------------------ | ------------------ |
| Clock | 300 MHz met, 0.02 ns to spare | |
| LUTs | 26,285 | 22% |
| Registers | 28,271 | 12% |
| DSPs | 189 | 15% |
| Memory | 17 block RAMs, 6 UltraRAMs | 12%, 9% |

- **Real weights, full size:** layer 2 of the quantised model, on the last of 48 tokens of a real text, simulated from
  the generated Verilog. All 2,048 values of the hidden state, the new K and V vectors and their
  scales match the Python model.
- **Small random layers** (512 elements, 4 query heads) run in `make test` against the plain-integer reference: from an
  empty cache, and across a block of 32 positions with a memory that stalls and delays writes.
- **Deliberate faults:** a scale written to the wrong place was caught. Not waiting for K and V to reach DRAM was first
  missed, because the simulated memory wrote too quickly. With 1,000 cycles of delay it is caught.
- **Time:** 439,184 cycles for that layer, with a memory that delivers one beat per cycle after 100 cycles. Reading takes
  419,637 of them. The other 19,547 are vector work and waiting, 2.3 ms per token at 240 MHz instead of the 0.9 ms
  estimated. With the output projection that gives about 16 tokens/s at this position.
- **Margin:** 0.02 ns at 300 MHz is nothing, but at the 240 MHz we need there is 0.8 ns.

### Complete model

2026-12-20, phase 2 and 4b. The same unit now also does the embedding, the loop over the layers, the final norm and the
output projection, and keeps the 20 best candidates for the next token.

| | Complete model | Share of the KR260 |
| - | ------------- | ------------------ |
| Clock | 300 MHz met, 0.005 ns to spare; 240 MHz needed | |
| LUTs | 29,125 | 25% |
| Registers | 30,385 | 13% |
| DSPs | 190 | 15% |
| Memory | 17 block RAMs, 6 UltraRAMs | 12%, 9% |

- **It generates text.** The generated Verilog, simulated with Verilator on the complete 917 MB model image, continues
  "The capital of France is" with " Paris. The population of Paris is ". For each of the 8 new tokens, all 20
  candidates and their logits match the Python model (`make check-model`).
- **Thinking mode:** a chat question of 36 tokens, then 10 new ones: "<think> Okay, let's see. There's". All 200
  candidates match. This run used the Verilog from before a change that only made the INT8 converter faster.
  A short run (40 candidates) and all tests were repeated after it.
- **Time per token:** 14.85 million cycles with an almost empty context, so 62 ms or 16 tokens/s at 240 MHz. For a prompt
  token without output projection it is 12.26 million cycles, 51 ms. The simulated memory delivers one beat per
  cycle, which at 240 MHz is 80% of the KR260's peak. The real memory is not measured yet.
- **Not covered at full size:** contexts beyond 48 positions. Small tests cover the attention unit up to 8,192 positions.
- **Random choice on the ARM processor:** the hardware delivers the 20 best candidates, and software applies temperature
  and top-p. That is little work once per token, and saves an estimated 5,000 LUTs.
- **Leading zeros again:** a 32-bit count in the INT8 converter held the first version at 292 MHz.

### Complete chip

2026-12-20, phase 5. The model with its four memory ports and control registers (`OpenLLM.Board`), connected to the ARM
processor. Built up to the bitstream for the KR260 (`make bitstream`, about 10 minutes).
Figures for one position per pass; since then the chip handles [four](#four-positions-per-pass).

| | Complete chip | Share of the KR260 |
| - | ------------- | ------------------ |
| Clock | 250 MHz met, with 0.078 ns to spare | Needed: 240 MHz |
| LUTs | 32,398 | 28% |
| Registers | 35,859 | 15% |
| DSPs | 190 | 15% |
| Memory | 24.5 block RAMs, 6 UltraRAMs | 17%, 9% |

- **Same answers:** the complete model in simulated hardware, now controlled only through its registers and reading
  through the four ports, gives the same 20 candidates as the Python model (`make check-model`). It runs twice: with a
  steady memory, and with one that pauses and answers late at random. 40 candidates each, 0 wrong.
- **Block RAM varies between builds:** 17 in the build before, with 33,083 LUTs. Vivado puts one buffer of 64 × 512 bits
  either in 7.5 block RAMs or in about 600 LUTs.
- **Little time lost:** 14.87 million cycles per token with output, against 14.85 with a simplified memory. At 250 MHz
  that is 59 ms, or 16.8 tokens/s. A prompt token takes 12.27 million cycles, 49 ms.
- **Slow memory:** with the random pauses a token takes 19.8 million cycles, 12.6 tokens/s. That is a stress test, not a
  forecast.
- **Reading:** 6,400 beats in 6,556 cycles at a delay of 100 cycles, so 98% of the possible speed.
- **The accelerator alone** reaches 304 MHz with 31,531 LUTs. Ports and registers add about 2,400 LUTs to the model.
- **Tests catch errors:** four deliberate faults (buffer overflow, writes reported too early, pieces out of order, a start
  while busy) each made a test fail.

Not checked: anything on a real board. That includes the real delay and bandwidth of the memory, whether HP1 and HP2
hinder each other, and Linux leaving the upper 2 GB free.

### Software that drives the chip

2026-12-20, phase 4a. A Python program ([`host/`](../host/)) that uses the chip only through its registers, as on the board.
For now the registers are those of the simulated hardware.

- **Same text:** with the complete model, "The capital of France is" continues with " Paris. The population of Paris is ",
  as in the Python model (`make simulate NEW=8 ARGS="--temperature 0"`).
- **Chat with thinking:** "What is 2 + 2?" starts with "<think> Okay, the user is asking". Cut off after 8 tokens, because
  the simulation needs about 30 seconds per token, and more when two run at once.
- **Same candidates:** `make check-model` now uses this program too. 160 candidates, 0 wrong, with a steady and with a
  randomly pausing memory. One changed number in the expected values is reported as an error.
- **Text conversion and chat format** match Hugging Face's `transformers` on all samples, in several languages
  (`make test-host`, 33 tests).
- **Earlier tokens are reused:** in a conversation only the new part of the text goes through the chip. Earlier thinking is
  left out, as Qwen3 expects, so the last answer runs again without it.
- **Interface file:** the model image made from it is identical to the one before.

Not checked: a long answer up to its stop token on simulated hardware (covered by tests with an imitated chip), and
anything on a real board. Access to the real registers and memory is still missing.

### Four positions per pass

2026-12-20, step 2 of the [next steps](qwen3-plan.md#next-steps-after-the-complete-chip). One pass over the weights now
serves up to four tokens: of a prompt, or while writing a chosen token and up to three [guesses](#guessing-in-the-software).

| Complete chip | One position | Four positions | Share of the KR260 |
| - | ---------- | -------------- | ----- |
| Slack at 250 MHz; 240 MHz needed | 0.078 ns | 0.085 ns | |
| LUTs | 32,398 | 38,777 | 33% |
| Registers | 35,859 | 48,644 | 21% |
| DSPs | 190 | 601 | 48% |
| Block RAMs, UltraRAMs | 24.5, 6 | 68.5, 12 | 48%, 19% |
| Cycles of a pass with output, almost empty context | 14.87 million | 16.38 million | |

- **Same results:** the complete Qwen3-1.7B in simulated hardware gives the candidates of the Python model after every
  position, in passes of 1, 2, 3 and 4 tokens: 280 checked, 0 wrong (`make check-model`).
- **Small random models** match the reference in plain integers in all pass sizes, across a block of 32 positions, and with a
  memory that stalls. All 38 tests pass.
- **Clock of the model alone:** 284 MHz. The longest path goes from the vector memories into the multipliers.

Speed at 250 MHz, calculated from these cycles. "With guessing" is the average over saved answers
to maths problems, see [below](#guessing-in-the-software).

| | One position per pass | Four positions per pass |
| - | --------------------- | ----------------------- |
| Prompt of 1,000 tokens | 51 s | 15 s |
| Prompt of 4,000 tokens | 3.8 min | 1.2 min |
| Prompt of 8,000 tokens | 8.5 min | 2.8 min |
| Writing, empty context | 16.8 tokens/s | 28 tokens/s, with guessing |
| Writing, 2,048 tokens in context | 14.9 tokens/s | 23 tokens/s, with guessing |
| Writing, 8,192 tokens in context | 11.1 tokens/s | 16 tokens/s, with guessing |

The long contexts are slower than first estimated (2.2 minutes for 8,000 tokens), because K and V are read twice.

**Two products per DSP.** Two token positions multiply the same weight, and two query heads multiply the same K element. So
one DSP slice can do both products at once: `(second * 2^18 + first) * weight`. The adder trees add both as one number and
separate them at the end. A pair of positions then needs 128 DSPs, and gives both query heads of one position in attention.
Each block placed and routed alone for the KR260, at 300 MHz:

| | Engine before, 1 position | New engine, 4 positions | Complete model before | With the new engine, 1 position |
| - | ------------------ | ----------------------- | ------------- | -------------------- |
| Slack at 300 MHz | 0.13 ns | 0.07 ns | 0.005 ns | 0.157 ns |
| LUTs | 14,257 | 11,011 | 29,125 | 19,640 |
| Registers | 9,883 | 7,099 | 30,385 | 25,363 |
| DSPs | 10 | 272 | 190 | 318 |
| Block RAMs | 15 | 58 | 17 | 24.5 |

- **Same results:** all engine, attention, small-model and board tests pass, including the largest possible sums with every
  combination of signs. With the new engine, the complete Qwen3-1.7B in simulated hardware still gives the same candidates as
  the Python model: 160 checked, 0 wrong (`make check-model`).
- **Vivado has to be told.** Left alone, it built most multipliers from LUTs: 34,100 LUTs and only 55 DSPs. An attribute on
  each product (`use_dsp`) solves it.
- **Two cycles later:** the sums appear 13 cycles after the last beat of a row instead of 11. That does not limit the speed.

**The rest of the design:**

- **Attention in two rounds.** Two attention units serve positions 1 and 2, then K and V are read again for positions 3 and 4.
  That takes as long as reading once at half speed, and needs no extra memory for running sums. With one or two
  positions there is only one round.
- **The vector unit and the INT8 converter take turns:** they serve one position after the other. Their memories became
  deeper, not wider.
- **Up times SiLU(gate)** first goes back to the wide memory, because the INT8 converter needs all of one vector at a time.
  That costs about 0.2 ms per position.
- **A list of 20 candidates for each position,** because checking guessed tokens needs all of them.

### Guessing in the software

2026-12-20. [`host/guesser.py`](../host/guesser.py) looks for the last place where the latest tokens appeared before, in the
question or the answer, and guesses that the same tokens follow again. The longest match counts, up to 3 tokens. After a
match of 2 or 3 tokens it guesses 3, after a single one only 1. The chip checks the guesses in the same pass.

Replay of the 131 finished `w4a8` thinking answers, 317,454 tokens, with the same program code and the measured cycles at
250 MHz (`make lookup`):

| Most guesses | Tokens per pass | Positions per pass | Tokens/s | Slowest and fastest answer |
| ------------ | --------------- | ------------------ | -------- | -------------------------- |
| 0 | 1.00 | 1.00 | 15.1 | 13.4 to 16.5 |
| 1 | 1.45 | 1.87 | 21.3 | 19.6 to 23.5 |
| 2 | 1.65 | 2.45 | 22.5 | 19.8 to 26.1 |
| **3** | **1.76** | **2.97** | **23.8** | **20.6 to 28.2** |

- **The text never changes.** Every token is chosen from the candidates after the tokens really chosen before it, with the
  same random numbers. A test compares 900 random answers with and without guessing, including limits, stop tokens, the end
  of the context and the cache afterwards.
- **In simulated hardware** the complete model continues "Rome is the capital of Italy. Paris is the capital of France.
  Berlin is" with " the capital of Germany. What is the capital of England?" both with and without guessing, with the same
  random seed. The 12 tokens come at 25.5 instead of 16.7 tokens/s, calculated from the cycles at 250 MHz.
- **Why fewer guesses after a short match:** they are rarely right, and with a long context a third position costs a second
  reading of K and V. Always guessing 3 gives 18.0 tokens/s instead of 18.7 at 4,000 additional tokens of context.
- **Only maths so far.** Text that repeats itself less, such as a story, will gain less; code probably gains more. A wrong
  guess costs up to 10% of a pass with a short context, and up to 40% with a full one.

### Memory test

2026-12-20. The speed of the model depends on the memory, and so far that speed is an assumption. A small separate design,
`OpenLLM.Board.MemoryTest`, will measure it on the board before the model runs there. `host/memory_test.py` controls it.

- **Checks:** it fills the memory with a pattern that depends on the address, reads everything back and counts wrong beats,
  with a random seed, with all zeros and with all ones.
- **Measures:** GB/s, the delay of the first data, and the waiting time of each port, for one long read (as for weights)
  and for K and V at three context lengths. From the long read it predicts tokens/s.
- **Same path as the model:** it uses the model's own reader and memory ports.

| Simulated memory | One long read | K and V, 100 positions | 1,000 | 8,192 |
| ---------------- | ------------- | ---------------------- | ----- | ----- |
| 100 cycles delay | 15.9 GB/s | 11.1 | 15.2 | 15.9 |
| With random pauses | 11.7 GB/s | 6.8 | 10.1 | 10.3 |

These numbers show that the measurement works. They say nothing about the real memory: the simulated one delivers as fast
as the ports allow (16 GB/s), and its pauses are invented.

- **Planted errors:** a broken address line gave 32,768 wrong beats of 32,768; one flipped bit gave exactly 1; a port
  that pauses every fourth cycle gave 12.0 instead of 15.9 GB/s, with no wrong beats.
- **Size:** 6,356 LUTs (5%), 7,909 registers, no DSPs or block RAM; 250 MHz with 0.319 ns slack.
- **Model rechecked**, because both designs now share the code for the register bus: all 40 hardware tests pass, and the
  complete model gives 280 candidates, 0 wrong.
- **Model's chip corrected:** its first rebuild missed 250 MHz by 0.016 ns. The signal "beat used" from the model reached
  the buffers of all four ports within one cycle. A second register at the output of the memory ports now separates
  them, at no cost in cycles: 0.120 ns slack, 38,272 LUTs (33%), 48,969 registers, 601 DSPs, 68 block RAMs, 12 URAMs,
  4.3 W estimated. The build now stops with an error if a chip misses its clock.
- **Safety:** on the board the test overwrites 2 GB. The program refuses to start if Linux uses any of that memory.
- **Not tested:** anything on a real board. That includes the register access of `host/board.py`, which was only tested
  on an ordinary file.

### Software for the board

2026-12-20. The programs in `host/` now also run on the board (`--board`), and `make board-package` collects everything the
board needs. The steps are in the [board guide](board-setup.md). **Nothing has run on a real board yet.**

| Decision | Reason |
| -------- | ------ |
| The start-up option `mem=2047M` keeps Linux out of the upper half | One line in `/etc/default/flash-kernel`, instead of a changed device tree. The kernel source shows that memory is kept from the lowest address. The last megabyte of the lower half belongs to the board's firmware, and 2,048 could give Linux the first megabyte of the upper half |
| Registers and memory through `/dev/mem` | No driver of our own. The processor does not cache this memory, so it always sees the same as the chip |
| The model file is read straight into that memory, in whole pages | Uncached memory allows only aligned accesses |
| The overlay sets the clock, then the port widths and a reset | The configuration of the FPGA does not contain the processor's clock and port settings |
| Python packages are copied along | The board may have no internet |

**Checked without a board:**

- The chip of the memory test read the complete model in simulation and got the sum of the file.
- **Against Ubuntu's image for the board** (24.04, 2025-04-23): it contains `xmutil`, `rsync` and Python 3.12; its kernel
  allows `/dev/mem` outside its own memory and has the drivers for clock and ports; the overlays fit its device tree.
  `make` is missing, so the board gets a script instead.
- `xmutil` reports success even if loading fails. The script checks its answer, because using a chip that is not there
  can freeze the board.
- The port settings agree with the ones that Vivado exports.
- The setup script works on copies of the settings file, with a stand-in for `flash-kernel`.
- The packaged software runs on an emulated ARM processor: text conversion, loading and registers, with ordinary files
  in place of the real memory.

**Only the board can show:** whether `board/openllm` as a whole, loading a chip, the access to it and the memory limit work
together, the real clock, and the loading time. The memory test measures the clock, because every speed depends on it.

### Writing on its own, kept aside

2026-12-21. Step 3 of the plan is built on the branch `chip-writing`: the chip chooses the next token itself, stops at
stop tokens or a limit, and writes the answer into a buffer that the software reads. On the simulated chip it gave the
same tokens as the software for the same seed, and the full design still met 250 MHz with 2,410 more LUTs.

**Not merged into `main`**, because nobody guesses in that mode: each pass gives one token instead of about 1.76, so it is
about 1.7 times slower than the software choosing with guessing. The software already gets everything it needs from
the chip to guess, so the only cost of the normal mode is the round trip to the ARM processor between passes.

**On the board:** measure that round trip (total time minus chip time), to know what the normal mode costs.

**Guessing stays in the software.** Guessing in hardware is ruled out for good (decision of 2026-12-21).

## Device choice and use of block RAM

2026-12-19. Replaced by the [Kria board decision](#board-choice), but the findings on block RAM and lookup still
hold. Device figures are from AMD's DS180 v2.6.1.

| | XC7V2000T (planned at the time) | XC7VX1140T | XC7VX690T |
| - | ------------------ | ---------- | --------- |
| LUTs | 1,221,600 | 712,000 | 433,200 |
| DSP slices | 2,160 | 3,360 | 3,600 |
| BRAM36 | 1,292 (5.95 MB) | 1,880 (8.66 MB) | 1,470 (6.77 MB) |
| Dies | 4 | 4 | 1 |
| PCIe | Gen 2 x8 | Gen 3 x8 | Gen 3 x8 |

- **The device does not set the speed; memory bandwidth does.** With one DDR3-1600 channel all three give
  the same 7 to 11 tokens/s. Two channels give 14 to 21.
- **Block RAM cannot replace DRAM.** On the XC7VX1140T all of it holds under 1% of the weights, or the KV
  cache of about 130 tokens. One layer of weights is 26.8 MB.
- **Block RAM can buy speed by sharing each read.** Weights read once can serve several token positions if
  their vectors are kept on chip. Prompts can always use this; generation can if later tokens are guessed.
- **Board:** we found none with the XC7VX1140T. AMD's VC709 has an XC7VX690T and two DDR3 modules.

### Guessing by lookup

Guess the next tokens by copying what followed the last occurrence of the latest tokens, then check them all
in one pass. Output quality is unchanged. This first replay led to the decision for four positions; the program that was
built and its speed are [above](#guessing-in-the-software). Replay of the 34 finished `w4a8` thinking answers at that time:

| Match | Guess up to | Tokens per pass | Positions per pass |
| ----- | ----------- | --------------- | ------------------ |
| 2 tokens | 3 | 1.59 | 2.8 |
| 2 tokens | 7 | 1.74 | 4.8 |
| 2 tokens | 15 | 1.79 | 9.0 |
| 3 tokens | 7 | 1.58 | 3.4 |
| 4 tokens | 7 | 1.44 | 2.5 |

Eight positions per pass is a good size. The rate is for maths reasoning; other text may repeat less.

Rough effect of eight positions, if the engine keeps up with memory and the vector unit stays at 4 lanes:

| | One channel | One channel, 8 positions | Two channels, 8 positions |
| - | ----------- | ------------------------ | ------------------------- |
| Tokens/s, empty to full context | 10.9 to 7.2 | 18 to 12 | 35 to 24 |
| 1,000-token prompt | 77 s | 11 s | 6 s |

Cost for one channel: about 1,700 DSPs and 260 BRAM36. That is 51% of the DSPs of the XC7VX1140T and 79% of
the XC7V2000T's, unless some multipliers are built from LUTs. Two channels need about twice the multipliers.

**Also noticed:** sampling keeps only the 20 largest logits, so the planned buffer for all 151,936 logits
(75 BRAM36, over half of the block RAM estimate) could become a 20-entry sorted list.

## Board choice

2026-12-19. Prices are from web search results and will change.

| Board | Price | Why, or why not |
| ----- | ----- | --------------- |
| **AMD Kria KV260** (replaced by the [KR260](#change-to-the-kr260)) | $249 list, about $284 at a distributor | 19.2 GB/s of DDR4, own ARM processor and Ethernet |
| AMD VC709 (XC7VX690T) | $6,700 used, about $8,760 new | Two DDR3 channels, but expensive and needs a PC with a PCIe slot |
| XC7VX690T module | About $4,600 | Module only |
| Alveo U50 or Varium C1100, used | From about $1,100 to $1,500 | Much faster memory, but needs a PC and possibly a paid licence |

- **Speed (estimate):** 17 tokens/s with an empty context and 11 with a full one, against 11 and 7 for the
  Virtex-7 plan, because memory bandwidth is 50% higher.
- **Evidence that it works:** a [published design](https://arxiv.org/abs/2502.10659) runs a 4-bit Llama 2 7B on the KV260 at
  about 5 tokens/s, at 300 MHz, with 67% of the LUTs and about 84% of the memory bandwidth. It runs without an
  operating system; we plan to use Linux, whose own memory traffic may cost some bandwidth.
- **Tools checked:** Vivado 2025.2 on the development machine synthesised, placed and routed a one-multiplier design
  for `xck26-sfvc784-2LV-c` and wrote a bitstream for a single register, with no licence file. This proves tool
  support only, not that our design fits or meets timing.
- **Risks:** LUTs (51% estimated), the 240 MHz clock, and the bandwidth really reached through the four memory
  ports.

### Change to the KR260

2026-12-20. The KV260 (SK-KV260-G) has a lead time of 26 weeks, and Farnell and Mouser have none in stock. Farnell has
the KR260 (SK-KR260-G) for slightly under CHF 350, about CHF 105 more than its KV260 price.

| | KV260 | KR260 | Effect on this project |
| - | ----- | ----- | ---------------------- |
| FPGA | `xck26-sfvc784-2LV-c` | The same | None: all measured sizes and clock speeds still apply |
| Memory | 4 GB of 64-bit DDR4-2400 | The same | None: the speed estimates still apply |
| Network | 1 Ethernet port | 4 Ethernet ports and SFP+ | One port is enough |
| Power supply | 12 V, 3 A | 12 V, 3 A; 5.5 mm plug, 2.5 mm pin, positive centre | May have to be ordered separately |

- **Checked:** the FPGA part of both boards and the KR260's memory settings in the board files of Vivado 2025.2, and the
  KR260 data sheet (DS988 v1.0). Nothing has been run on either board.
- **What changes:** the board setting in Vivado and the Linux setup. The generated hardware stays the same.
- **Measurements before this date** name the KR260 in this document, but were made for the FPGA part that both boards share.

## Comparison with a published design

2026-12-21. Li et al., "Pushing up to the Limit of Memory Bandwidth and Capacity Utilization for Efficient LLM Decoding
on Embedded FPGA", DATE 2025 ([arXiv:2502.10659](https://arxiv.org/abs/2502.10659)), runs Llama 2 7B on the KV260: the
same FPGA and the same 19.2 GB/s memory as our KR260. **Their numbers are measured on a board; ours are estimates from
simulation and synthesis.**

| | The paper | Our design |
| --- | --- | --- |
| Model | Llama 2 7B, 3.5 GB of weights | Qwen3-1.7B with thinking mode, about 4 times smaller |
| Weights | 4-bit, groups of 128 (AWQ) | 4-bit, groups of 32 (GPTQ) |
| Arithmetic | 16-bit floating point | Integers only: INT8 activations, fixed-point logits |
| KV cache | 8-bit | 8-bit |
| Context | Up to 1,024 tokens | 8,192 tokens |
| Clock | 300 MHz | 250 MHz |
| LUTs | 78,000 (67%) | 40,624 (35%) |
| DSPs | 291 (24%) | 601 (48%) |
| Block RAM / UltraRAM | 36.5 / 10 | 68 / 12 |
| Power, Vivado estimate | 6.6 W | 4.3 W |
| Operating system | None | Linux in the lower 2 GB |
| Positions per pass | 1 | 4, with guessing in the software |
| Speed | 4.9 tokens/s, measured | 22 tokens/s with guessing, measured on one answer; 16 without, from the measured memory speed |
| Memory bandwidth used | 84.5%, measured | 81%, measured (15.47 of 19.2 GB/s); 83% assumed in our estimates |
| Quality | Not reported | Measured on thinking problems against the original |

- **Tokens per second cannot be compared directly**, because their model is 4 times larger. The fair comparison is the
  share of the memory bandwidth used. They measured 84.5% without an operating system; we measured 81% with Linux on the
  same memory.
- **We go past their limit.** Their best case is one token per read of all the weights. Checking four positions per pass
  with guessing gives us about 1.76 tokens per read.
- **The same memory split.** They also keep the model in the upper 2 GB. Their 7B model leaves no room for Linux; ours does.
- **Different arithmetic.** Their 16-bit floating point costs LUTs. Our integers take half the LUTs and more DSPs.
- **Context.** Our speed falls from about 17 to 11 tokens/s (without guessing) as the context fills. The paper does not say
  how its speed depends on context, and 1,024 tokens are too few for thinking answers.
- **Source:** the paper's web page was cut off when read, so its comparison with other devices and its conclusions were
  read from a summary only.

## Download for testers

2026-12-21. Our board arrives in February 2027, so we ask people who already have a KR260 or KV260 to try the design.
`make board-download` packs both chips, the software, the 4-bit model, the licences and the
[tester's guide](board-testers.md) into one file of 828 MB. Testers need neither Vivado nor a GPU.

- **Rebuilt from `main` first,** because `temp/board` still held the chip of the branch `chip-writing`. Packing that chip
  with the software of `main` would have given a package that cannot work. Rebuild both chips after changing branches.
- **Checked:** the new files are identical, bit for bit, to those built from `main` on 2026-12-20. Both chips meet 250 MHz
  (slack 0.120 ns and 0.319 ns). In simulation, 280 candidates of the complete model were checked, 0 wrong, and the memory
  test found 0 wrong beats. The unpacked model has the expected size and sum.
- **New on the board:** `./openllm report` runs both tests and one question and writes `report.txt`; `./openllm undo`
  takes the set-up back. Set-up and undo were tested on copies of the system files, `report` not yet.
- **Not checked:** anything on a real board, and the KV260 in particular.
- **Corrected:** the comparison with the published design showed the size of the `chip-writing` chip.

## Rules for designs that reuse these modules

2026-12-26. The memory ports, register bus, AXI types and `tools/board.tcl` can serve other designs as a library. Three
things that do not fail here would trip up such a design, and one limit of the board set-up is worth knowing.

- **tokenizers is limited to versions below 1.0.** tokenizers 1.0.1 is out, and with it `host/text.py` fails at once:
  `'tokenizers.Tokenizer' object has no attribute 'encode'` (measured). The same call works with 0.23.3, the version in
  the lock. The board package installs the locked version, so nothing failed so far; re-locking or installing with pip
  would have given 1.0.1. The limit is now in `host/pyproject.toml`, and the new lock still has 0.23.3.
  The test suite itself cannot run with 1.0, because `transformers`, its reference, does not accept tokenizers 1.0 yet.
- **Bursts must stay within a page of 4 KiB.** `OpenLLM.Board.MemoryPorts` now says so in its header and at
  `memoryPorts`. From the code: otherwise the pieces after the end of the page wrap to the start of the same page, and a
  piece that crosses the end is an AXI burst across 4 KiB, which AXI forbids. The simulator stops with "wrong burst".
  Our own design keeps to this rule; a design that makes bursts starting anywhere has to cut them first. Comments only.
- **`tools/board.tcl` reads one Verilog file.** Now said at the top of the script; a design that Clash writes as several
  files must be joined first. Our two designs are one file each. The logic is unchanged, so no new build was needed.
- **Only one `mem=` option at a time.** Our set-up adds `mem=2047M`. Another project on the same board with its own
  `mem=` option conflicts with it, so `doc/board-setup.md` now says to remove that option first.

Tests after the changes: `make test-host` 50 passed, `make test` 40 examples, 0 failures.

## First run on a real board

2026-12-28. A tester ran the test package (`2f39245`) on a KR260 rev B with Ubuntu 24.04.2 (kernel 6.8.0-1015-xilinx).

**Works, measured:**
- Ubuntu starts with `mem=2047M`; Linux uses memory only up to 0x7fefffff. Both chips load.
- The chip's clock: about 246 MHz, measured roughly by the software against 250 MHz; within the 5% that the test allows.
- Memory: 2 GB filled and read back three times, 0 wrong beats.
- Speed of a long read: 15.42 GB/s, 80% of the peak (our estimates assumed 83%). The test turns this into 16.2 tokens/s
  without guessing, against 16.7 estimated. KV reads: 45% of the peak for 100 positions, 75% for 1,000, 79% for 8,192.
- The model is loaded, and the chip reads the same sum over it as the file has.
- The cycles of a pass match the simulation, with the board's memory slightly slower: 12.75 million for a pass without
  output (12.27 in simulation with a beat every cycle), 15.39 million with output (14.87), 16.83 million for four
  tokens (16.38). So the chip runs through all layers and reads all weights.

**Fails:** all 280 candidates are wrong, and the chat writes nonsense. So the chip computes wrong values, although the
control flow and the memory work.

**What the memory test does not show:** the chip fills and reads back its own pattern, and the model check compares
only a sum. Neither notices if the processor and the chip see bytes in different places. Nor do they show whether data
that the chip writes during a pass (K and V) is visible when it reads it back right away.

**Ruled out, measured in simulation:** that the design relies on zeros in memory it has not written. The simulator now
fills all memory after the model with noise, as on a board after the memory test; the complete model still gives 280 of
280 candidates right.

**Next, on the board:** `./openllm diagnose`. It checks that the processor and the chip see the same bytes in both
directions, at the start of the KV cache and at the end of the memory, and runs one layer and all layers with each pass
twice. If only the second run of one layer is right, K and V are read before the written values are visible.

**Result of the diagnosis,** 2026-12-29, same tester and board:

- **The processor and the chip see the same bytes.** In both directions, at the start of the KV cache and at the end of
  the memory, 0 differences. So a different order of the bytes is ruled out at the places tested.
- **One layer is already wrong:** 80 of 80 candidates, at positions 0 and 4, in the first and the second run. The best
  score found for the first token is 44, where 3680 is expected.
- **All 28 layers:** also 80 of 80 wrong each time, but with scores of the usual size (3983, where 3253 is expected).
- **K and V read too early is not the whole explanation:** then the second run of one layer should have been right.
- **Not known:** the cause, and whether two runs of the same pass give the same wrong candidates; the tool does not
  print that.

**Decision:** no more tests by the tester. The search continues on our own board, expected in February 2027.

**Cause found,** 2026-12-29: Vivado 2025.2 built some wide products wrongly. A product that is too wide for one DSP slice
is spread over several. In 5 of the 601 slices of the tester's chip, the input that comes from the neighbouring slice had
no register (`AREG=0`), while the other input had two. So parts of two different numbers were added. Small positive numbers
came out right, negative ones wrong, from the first norm on.

- **Where:** the second product of the vector unit (3 of 4 lanes) and the scaling of the value sums (2 of 4).
- **Why nothing showed it:** the Verilog is right, so simulations pass, and Vivado gives no warning. The same product built
  on its own is right too, and another build of the same Verilog had 12 such slices.
- **How it was found:** by simulating the netlist after synthesis. For one layer, the netlist of the tester's chip gives
  exactly the first five wrong candidates seen on the board (token 89267 with score 44, and so on).
- **Fix:** `wideProduct` in `OpenLLM.Arithmetic` splits wide products into parts of one slice each, with the same number of
  cycles. An attribute that keeps Vivado from moving the input registers (`dont_touch`) was not enough: 2 slices stayed wrong.
- **Guard:** `tools/board.tcl` now stops the build if it finds such a slice. `make check-netlist` compares one layer of the
  netlist with the Python model. It uses the netlist after synthesis, so not what place and route change afterwards.

| Corrected chip | |
| - | - |
| Hardware tests | 40 examples, 0 failures |
| Complete model, simulated from the Verilog | 280 candidates, 0 wrong |
| One layer, eight tokens, simulated from the netlist after synthesis | 160 candidates, 0 wrong (old chip: 160 wrong) |
| Slack at 250 MHz | 0.095 ns (before: 0.120) |
| LUTs, registers, DSPs, block RAMs, UltraRAMs | 40,624 (35%), 49,997, 601, 68, 12 |

**Not checked:** all 28 layers on the netlist. The decision above is replaced: the tester offered another run, with an update
of 1.8 MB (`temp/download/openllm-update.tar.gz`).

**The corrected chip works on the real board,** 2026-12-29, same tester and KR260:

| Measured on the board | |
| - | - |
| Candidates against the Python model, all 28 layers | 280 checked, 0 wrong (first chip: 280 wrong) |
| Memory, filled and read back three times | 2 GB, 0 wrong beats |
| Clock, measured roughly by the software | 248 MHz |
| Long read of the weights | 15.47 GB/s, 81% of the peak (assumed in the estimates: 83%) |
| Reading K and V of 100, 1,000 and 8,192 positions | 52%, 76% and 79% of the peak |
| Pass with four tokens from position 0 | 16.83 million cycles, 69 ms (simulated: 16.38 million) |
| Pass with one token and output, position 6 | 15.38 million cycles, 62 ms |
| A question with thinking, 1,000 tokens written, prompt of 23 tokens | 46 s, so 21.7 tokens/s, everything included |
| The same, by the chip's own cycles at 250 MHz | first token after 0.35 s, then 22.2 tokens/s |

- **The bug explains the whole failure:** the only change to the chip is the wide products, and all candidates are right now.
- **Speed:** without guessing, the memory test predicts 16.3 tokens/s with a short context (estimated: 16.7). With guessing,
  22.2 tokens/s in this one answer; the estimate of about 24 was an average over maths answers, so the two do not compare
  directly.
- **The text:** asked for the primes between 10 and 30, it finds the right six. It was still thinking when the limit of 1,000
  tokens stopped it, and it checks the same numbers three times.
- **A chat with a long answer,** same day and board (`./openllm chat`, a function asked in four programming languages): 3,878
  tokens in 168 s, 23.1 tokens/s with everything included; by the chip's cycles at 250 MHz 0.40 s to the first token, then
  23.5 tokens/s. The answer ended on its own. It repeats itself a lot, which suits guessing.
- **That answer is wrong,** although fluent: it defines the Ackermann function with A(0, n) = n and A(m, 0) = A(m-1, n), instead
  of n + 1 and A(m-1, 1), so it gives 0 for every m > 0. The OCaml code lacks `rec`, and the Zig code is not valid Zig. The
  candidates of the chip equal those of the Python model wherever compared, so this points to the model rather than the chip.
  Whether the original 16-bit model does better here was not tested.
- **Not measured:** speed at a fixed long context, without guessing; power; and the KV260.
