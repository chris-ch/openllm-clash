# Qwen3-1.7B implementation plan

Run Qwen3-1.7B on an FPGA with 4-bit weights, INT8 activations, an INT8 KV cache and an 8,192-token
context, with thinking mode working. All sizes are in the [size specification](qwen3-sizes.md).

**Status, 2026-12-29:** the complete chip runs on a real KR260, with the right results and 22 to 24 tokens/s
([results](qwen3-results.md#first-run-on-a-real-board)). The size and speed figures below are the estimates of the planning, unless
they say otherwise.

## Target

| Item | Value |
| ---- | ----- |
| Model | [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) |
| Weights | 4-bit, groups of 32, one 8-bit scale per group |
| Activations entering multipliers | INT8, one scale per vector |
| KV cache | INT8, one 16-bit scale per head vector |
| Hidden state between layers | 32-bit fixed point, ±32,768 |
| Compute | One shared engine with 256 multipliers |
| Thinking mode | Required |
| Context | 8,192 tokens, configurable (the model itself allows 40,960) |
| Prototype board | AMD Kria KR260 (`xck26-sfvc784-2LV-c`), Vivado 2025.2 without a licence |
| Memory | 4 GB of 64-bit DDR4-2400: 19.2 GB/s peak, 15.36 GB/s assumed (80%) |
| Clock | 240 MHz, needed to keep up with the memory; 300 MHz would cover its peak |

### Model shape

| Parameter | Value | Parameter | Value |
| --------- | ----- | --------- | ----- |
| `ModelDimension` | 2048 | `HeadDimension` | 128 |
| `HiddenDimension` | 6144 | `VocabularySize` | 151,936 |
| `NumLayers` | 28 | `SequenceLength` | 8192 |
| `NumQueryHeads` | 16 | RoPE base | 1,000,000 |
| `NumKeyValueHeads` | 8 | RMSNorm epsilon | 1e-6 |

Input and output embeddings are shared. There are no bias terms.

### Size and speed summary

| Item | Value |
| ---- | ----- |
| Weights, including scales | 914 MB |
| KV cache at 8,192 tokens, including scales | 477 MB |
| Total DRAM | 1.39 GB |
| Generation, empty context | 16.6 tokens/s |
| Generation, full context | 10.9 tokens/s |
| Generating 4,000 thinking tokens | 4.6 min |
| Wait after a 1,000-token prompt | 52 s |
| Wait after a 4,000-token prompt | 3.8 min |

Those are the estimates for one position per pass. Weights read once can serve several tokens if their vectors are kept on
chip. Since 2026-12-20 the chip handles four: the two prompt waits become about 15 s and 70 s, and guessing repeated text
raises generation to about 24 tokens/s on average ([results](qwen3-results.md#four-positions-per-pass)).

## What must change

The analysis of the Llama 2 design from before the work on Qwen3 began. That code was removed on 2026-12-20 and is kept
under the tag `llama2-final`; the new design is in `OpenLLM.*`.

### Already supported

Grouped KV heads (two query heads per KV head, as Qwen3 needs), SiLU-gated FFN, RMSNorm, shared
embeddings, and weights streamed from DRAM. The RoPE base only affects the cos/sin tables, which are
loaded from DRAM.

### Compute

- **Too many multipliers.** Every Q, K and V head has its own 64-lane `parallel64RowProcessor`, and
  the output projection has another. For Qwen3 that is 33 engines, 2,112 lanes and about 4,200 DSPs,
  against 1,248 on the KR260. All of them wait on the same weights port.
- **Slow FFN.** `FFNProjector` uses 4 lanes. The Qwen3 FFN would take 264 million cycles per token,
  or 1.3 s at 200 MHz.
- **Slow attention.** `KVCacheBankController` handles one element per cycle, about 300 cycles per
  cached position. At 8,192 positions that is roughly 0.34 s per token.
- **Activations in registers.** `rcColumn` is a full `Vec ModelDimension FixedPoint`: 65,536 bits per
  copy for Qwen3. This already causes Vivado to run out of memory.

One shared engine with 256 multipliers, fed from on-chip memory, replaces all of these. A 64-byte beat
carries either 128 weights, or 64 cached K values that are each used by two query heads. The weighted
sum of V uses a separate 128-multiplier unit, because it keeps a running sum per element.

### Numeric range

In the current RTL, `FixedPoint` is `SFixed 12 20`, with a range of ±2048, and its arithmetic saturates.
The sums in `RmsNormSeq`, `AttentionHead` and `parallel64RowProcessor` use that same type and are too
narrow for Qwen3. For example, the norm saturates once the mean square of 2,048 elements reaches 1.

The target architecture avoids this in three ways:

- Values are INT8 at the multipliers, and sums are integers wide enough for the worst case
  ([accumulator widths](qwen3-sizes.md#3-accumulator-widths)).
- The hidden state uses `SFixed 16 16`, for a range of ±32,768.
- The RMSNorm sum of squares is 64 bits wide, and its inverse square root is kept as a mantissa and
  an exponent.

### Data formats

- **4-bit weights.** `RowI8E` has one power-of-two exponent per row, which is likely too coarse for
  4 bits. Proposed layout for a 2,048-column row: 16 beats of weights plus 1 beat of 64 group scales.
  A 6,144-column row takes 48 + 3 beats.
- **Output matrix (WO).** It is stored per head, as 128-column rows. Merging the heads into
  2,048-column rows avoids wasting space on alignment.
- **INT8 activations.** Each vector is computed at 32 bits, then quantised once its largest value is
  known.
- **INT8 KV cache.** Each head vector takes exactly 2 beats. Scales are kept in a separate region so
  that vectors stay aligned.
- **Bursts.** AXI bursts must not cross a 4 KiB boundary, so the limit is 64 beats, not 256. Matrices
  are read as consecutive 4 KiB bursts.

### Model

- **QK-Norm.** New RMSNorm of size 128 on every query and key vector, after projection and before RoPE.
- **RoPE ordering.** The RTL rotates adjacent pairs (0,1), (2,3)…. Hugging Face weights pair element
  `i` with `i + 64`. The converter must reorder the Q and K rows and the QK-Norm weights to match.
- **Sampling.** Keep only the 20 best candidates instead of all 151,936 logits, which would need over half
  of the KR260's block RAM.
- **Host software.** Runs on the KR260's own ARM processor, under Linux. New safetensors converter, byte-level BPE tokenizer, chat template and stop tokens.

## Phases

Phases run in order, except that the converter and tokenizer (4a) can start once the number formats
are fixed at the end of phase 1.

### Phase 1: quantized model in Python

Decides whether the number formats work, before any RTL is written. We quantise the original model
ourselves rather than start from a published 4-bit checkpoint:

- The [MLX AWQ](https://huggingface.co/mlx-community/Qwen3-1.7B-4bit-AWQ) checkpoint adds an offset to
  every weight group, and defines no activation or KV cache format. It remains useful for comparison.
- [EdgeRazor](https://huggingface.co/zhangsq-nju/Qwen3-1.7B-EdgeRazor-4bit) has nearly the right formats,
  but was trained without thinking mode. Its INT8 rules are our starting point: one activation scale per
  256 elements, one KV scale per 128-element head vector.

The code is in [`python/`](../python/); results and decisions are logged in
[qwen3-results.md](qwen3-results.md).

1a. Baseline

- [x] Run the original model; record reference logits, perplexity and thinking-mode accuracy

1b. Weights

- [x] Quantise to signed 4 bits without offsets, in groups of 32, 64, 128 and 256
- [x] Compare plain rounding with a calibrated method (GPTQ or AWQ), calibrated on the model's own
      thinking output
- [x] Compare candidate encodings for the group scale

1c. Activations and KV cache

- [x] Model the INT8 KV cache
- [x] Model INT8 activations with one scale per vector, per 256 and per 32 elements; if still too coarse,
      16-bit activations
- [x] Repeat the thinking problems on a larger set for the original, 4-bit and INT8 models: 120, 121 and 118
      of 140, no measurable loss ([results](qwen3-results.md#larger-thinking-test))

1d. Exact integer model

- [x] Record the range of every intermediate value, up to 8,192 tokens, and confirm the ranges of the
      hidden state, SiLU output and logits ([results](qwen3-results.md#range-of-every-value)): SiLU output
      needs 18 bits instead of 16
- [x] Model the integer arithmetic exactly, including rounding, saturation and lookup tables: perplexity 16.25,
      no measurable loss ([results](qwen3-results.md#integer-arithmetic))
- [x] Write the chosen formats to [qwen3-numerics.md](qwen3-numerics.md), update the size specification, and
      export reference vectors for the RTL tests (`make vectors`)

**Done when**, compared with the original model:

- perplexity is within 8%,
- accuracy on the thinking-mode problems shows no clear drop,
- it does not loop or run out of tokens noticeably more often,
- and no accumulator saturates on the test text.

These limits are proposals. Perplexity alone is not enough, because small errors can build up over a long
chain of reasoning. If the limits are missed, consider 5- or 6-bit weights, or training with quantisation.

### Phase 2: shared engine, on the existing Llama models

Keeps the existing tests as the reference while the architecture changes.

**Changed on 2026-12-20:** instead of moving the Llama design over step by step, the Qwen3 layer is built new from
tested blocks (`OpenLLM.*`), with the 4-bit and INT8 formats of phase 3 from the start. The Python model is the
reference. Items below that only concern the migration are no longer needed.

- [ ] Size every accumulator from its inputs and term count, and add worst-case tests
- [x] Build the engine with 256 multipliers, checked against the test vectors: 14,257 LUTs, 300 MHz on the
      KR260 ([results](qwen3-results.md#shared-engine))
- [x] Build the INT8 converter and the V accumulation unit, checked against the test vectors: 1,547 and 3,245
      LUTs, 300 MHz ([results](qwen3-results.md#int8-converter-and-v-accumulation-unit))
- [x] Build the scores and exponentials, and connect them to the engine and the V accumulation unit as a complete
      attention head, checked against the test vectors: 17,500 LUTs, 300 MHz
      ([results](qwen3-results.md#attention-head))
- [x] Build the vector unit for RMSNorm, SiLU, the rotary encoding and additions, checked against the test vectors:
      3,239 LUTs, 300 MHz ([results](qwen3-results.md#vector-unit))
- [x] Connect all blocks into a complete Qwen3 layer. With real weights at full size it matches the Python model exactly:
      26,285 LUTs, 300 MHz ([results](qwen3-results.md#complete-layer))
- [x] Quantise activations to INT8 at the engine input
- [ ] Move the FFN, Q/K/V, WO and output projection onto it, one at a time
- [x] Move the Q·K product onto it and connect the V accumulation unit
- [x] Compute attention in two passes per KV head: all K, then all V
- [x] Merge the KV and weight memory ports into one, with bursts of at most 64 beats
- [ ] Remove the per-head engines and the `Vec` activation registers
- [x] Make the number of positions per pass a parameter of the engine; the first version uses 1
- [x] Synthesise for the KR260 and record area and timing; if it does not fit, stop and revise the engine

**Done when** `make test` passes, the 260K model matches a Python model using the same INT8 activations,
its generated text stays sensible, and synthesis finishes with one engine at 240 MHz or more. The
current 260K reference values assume 32-bit activations, so they must be regenerated.

### Phase 3: 4-bit weights and INT8 KV cache

- [x] Add the 4-bit row format, its DRAM layout and its parser
- [x] Apply group scales inside the engine
- [x] Quantise K and V on write; apply the scales on read
- [ ] Extend the layout round-trip tests to both formats

**Done when** the RTL matches the Python model exactly on a nano-sized model using both formats.

### Phase 4: Qwen3

4a. Host software

- [x] Converter from the quantised model to the DRAM image, including the RoPE reordering (`make image-model`)
- [x] Tokenizer, checked against the Hugging Face tokenizer on a mixed-language sample (`make test-host`)
- [x] Chat template, stop tokens, and a clean stop at 8,192 tokens ([results](qwen3-results.md#software-that-drives-the-chip))

4b. Hardware

- [x] Small and full-size configurations: `Shape` in `OpenLLM.Transformer.Layout`, instead of `model-qwen3-nano`
- [x] Add QK-Norm
- [x] Skip the output projection for all prompt tokens except the last
- [x] Replace the logits buffer with a sorted list of the 20 best candidates; the random choice moves to the ARM processor
- [x] Run the complete model in simulated hardware (`make check-model`): it generates the same text as the Python model
      ([results](qwen3-results.md#complete-model))

**Done when** `model-qwen3-nano` matches the Python model exactly, and the Python model running the
converted 1.7B image generates the same text as the phase 1 model.

A full 1.7B token takes over 14 million cycles, too slow for routine Clash simulation. Full-size RTL
checks should use single layers, or Verilator on the generated Verilog.

### Phase 5: full synthesis

- [x] Generate Verilog for the complete model
- [x] Add the adapter from the 512-bit port to the processor's four 128-bit memory ports
      ([results](qwen3-results.md#complete-chip))
- [x] Keep Linux out of the upper 2 GB of memory, with a limit at start-up instead of a device tree entry
      ([results](qwen3-results.md#software-for-the-board)); works on the board
- [x] Add the [control registers](qwen3-sizes.md#registers) the ARM processor uses to start the accelerator and read tokens
- [x] Place and route the complete chip for the KR260 (`make bitstream`): 250 MHz, now with 35% of the LUTs

**Done when** timing closes at 240 MHz or more with the memory adapter included.

### Phase 6: board

- [x] Measure the real memory bandwidth through the four ports, first with a small test design
  - [x] Build the test design and its program, and check them in simulation (`make check-memory`)
  - [x] Run it on the board (a tester's KR260, 2026-12-29)
- [ ] On our own board: follow the [board guide](board-setup.md): load the weights from the SD card, check them with the memory test
- [x] Compare the candidates with the Python model (`./openllm check` on the board): 280 checked, 0 wrong
- [ ] Measure speed at 0, 2,048 and 4,000 tokens of context

**Done when** the output matches and speed is within 20% of the [estimates](qwen3-sizes.md#8-work-and-time-per-token), or the gap is explained.

### Next steps after the complete chip

Agreed on 2026-12-20, in this order:

1. [x] **Simple software for the ARM processor**, needed for phase 6. It is also the reference for step 3.
   - [x] One definition of the registers and the memory layout, in Haskell, exported for the software (`make interface`)
   - [x] Python program in [`host/`](../host/): text to tokens and back, chat format with thinking mode, stop tokens, and
     the random choice among the 20 candidates
   - [x] The same program drives the simulated hardware (`make simulate`, `make simulate-chat`)
   - [x] Access to the real registers and memory on the board, and loading the model from the SD card; works on the board
2. [x] **Four positions per pass in hardware**, so that four tokens share each read of the weights. A 1,000-token prompt
   then takes about 15 s instead of about 50 s, and [guessing](qwen3-results.md#guessing-in-the-software) raises
   generation from about 15 to 24 tokens/s on saved answers ([results](qwen3-results.md#four-positions-per-pass)).
   - [x] Engine for four positions
   - [x] Memories, vector unit and INT8 converter for four positions in turn
   - [x] Two attention units, in two rounds for positions 3 and 4
   - [x] Candidates for each position; registers for up to four tokens
   - [x] The complete chip meets 250 MHz, with 35% of the LUTs and 48% of the DSPs
   - [x] Software: prompts in groups of four
   - [x] Software: guessing repeated text
3. [ ] **Generation loop, stop tokens and random choice in hardware**, so that the chip writes a whole answer on its own.
   This adds independence, not speed.
   - Built and checked in simulation on the branch `chip-writing`, but not merged: without guessing it is about 1.7 times
     slower than the software choosing with guessing ([results](qwen3-results.md#writing-on-its-own-kept-aside)).

Text conversion, the chat format, model loading and networking stay on the ARM processor.

## Open decisions

| Decision | Needed by | Default |
| -------- | --------- | ------- |
| Positions per pass | Step 2 of the [next steps](#next-steps-after-the-complete-chip) | 4, built |
