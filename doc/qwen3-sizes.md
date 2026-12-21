# Qwen3-1.7B size specification

Sizes for the target architecture described in the [implementation plan](qwen3-plan.md).

How to read the figures:

- **Exact**: follows from the model shape and the chosen formats (sections 1 to 6).
- **Estimate**: performance and FPGA resources (sections 7 to 9). Nothing has been synthesised yet.
- Units: 1 KiB = 1,024 bytes; MB and GB are decimal. A *beat* is one 64-byte transfer.

## 1. Model

| Parameter | Value | Index width |
| --------- | ----- | ----------- |
| Layers | 28 | 5 bits |
| Model dimension | 2,048 | 11 bits |
| FFN hidden dimension | 6,144 | 13 bits |
| Query heads | 16 | 4 bits |
| KV heads | 8 | 3 bits |
| Head dimension | 128 | 7 bits |
| Vocabulary | 151,936 | 18 bits |
| Context length | 8,192 | 13 bits |
| Query heads per KV head | 2 | 1 bit |
| Rotary pairs per head | 64 | 6 bits |

### Parameters

| Matrix | Rows × columns | Copies | Parameters |
| ------ | -------------- | ------ | ---------- |
| Embedding / output | 151,936 × 2,048 | 1 | 311,164,928 |
| Q | 2,048 × 2,048 | 28 | 117,440,512 |
| K | 1,024 × 2,048 | 28 | 58,720,256 |
| V | 1,024 × 2,048 | 28 | 58,720,256 |
| WO | 2,048 × 2,048 | 28 | 117,440,512 |
| W1 (gate) | 6,144 × 2,048 | 28 | 352,321,536 |
| W2 (down) | 2,048 × 6,144 | 28 | 352,321,536 |
| W3 (up) | 6,144 × 2,048 | 28 | 352,321,536 |
| Norm weights | 2 × 2,048 + 2 × 128 per layer, + 2,048 | | 123,904 |
| **Total** | | | **1,720,574,976** |

Input and output embeddings share one matrix.

## 2. Number formats

The exact arithmetic, including rounding and tables, is in [qwen3-numerics.md](qwen3-numerics.md).

| Value | Format | Bits |
| ----- | ------ | ---- |
| Weight | Signed integer, -8 to 7 | 4 |
| Weight group scale (32 weights) | Unsigned integer | 8 |
| Weight matrix exponent (197 matrices) | Signed power of two | 8 |
| Activation entering the engine | Signed integer, -127 to 127 | 8 |
| Activation scale, one per vector | 16-bit mantissa + 8-bit exponent | 24 |
| K and V cache element | Signed integer, -127 to 127 | 8 |
| K and V scale, one per 128-element vector | 11-bit mantissa + 5-bit exponent | 16 |
| Hidden state (residual) | `SFixed 16 16`, ±32,768 | 32 |
| Projection results before quantisation | `SFixed 16 16` | 32 |
| SiLU(gate) | `SFixed 10 8`, ±512 | 18 |
| Norm weight | `SFixed 12 20` | 32 |
| Rotary cos / sin | `SFixed 2 14` | 16 |
| Attention score | `SFixed 16 16` | 32 |
| Softmax exponential | `UFixed 1 17`, 0 to 1 | 18 |
| Exponential × V scale | `UFixed 9 17` | 26 |
| Logit of a sampling candidate | `SFixed 16 8` | 24 |
| Token identifier | Unsigned | 18 |

Fallbacks if one scale per activation vector is too coarse: one scale per 32 activations
(64 scales for 2,048 elements, 192 for 6,144), or 16-bit activations.

## 3. Accumulator widths

Widths are for the worst possible input, so none of these sums can overflow.

| Sum | Largest magnitude | Width |
| --- | ----------------- | ----- |
| One weight group: 32 × (INT4 × INT8) | 32,512 | 16 bits signed |
| Group sum × 8-bit scale | 8,290,560 | 24 bits signed |
| Full row, 2,048 columns (64 groups) | 530,595,840 | 30 bits signed |
| Full row, 6,144 columns (192 groups) | 1,591,787,520 | 32 bits signed |
| Q·K, 128 × (INT8 × INT8) | 2,064,512 | 22 bits signed |
| Softmax denominator, 8,192 terms | 2^30 | 31 bits unsigned |
| Weighted V, 8,192 × (26-bit × INT8) | 2^46 | 47 bits signed |
| RMSNorm sum of squares, 2,048 elements | 2^41 | 64 bits (`UFixed 42 22`) |
| RMSNorm sum of squares, 128 elements (QK-Norm) | 2^37 | Same 64-bit unit |
| Sampler sum of exponentials, 20 candidates | 2,621,440 | 22 bits unsigned |

The row accumulator is built 32 bits wide, and the V accumulator 48 bits wide to match a DSP slice.
Conversions back to a stored format round and saturate, and raise a flag in simulation if they saturate.

## 4. Weight layout

Each row starts with its group scales, followed by its weights. Every beat holds 64 scales or 128 weights.

| Row length | Scale beats | Weight beats | Total | Bytes |
| ---------- | ----------- | ------------ | ----- | ----- |
| 2,048 | 1 | 16 | 17 | 1,088 |
| 6,144 | 3 | 48 | 51 | 3,264 |

| Matrix | Beats per copy | Bytes per copy | Bytes, all layers |
| ------ | -------------- | -------------- | ----------------- |
| Embedding / output | 2,582,912 | 165,306,368 | 165,306,368 |
| Q | 34,816 | 2,228,224 | 62,390,272 |
| K | 17,408 | 1,114,112 | 31,195,136 |
| V | 17,408 | 1,114,112 | 31,195,136 |
| WO | 34,816 | 2,228,224 | 62,390,272 |
| W1 (gate) | 104,448 | 6,684,672 | 187,170,816 |
| W2 (down) | 104,448 | 6,684,672 | 187,170,816 |
| W3 (up) | 104,448 | 6,684,672 | 187,170,816 |
| **Total** | | | **913,989,632** |

Group scales add 6.25% to the weights. WO is stored as full 2,048-column rows, not per head.

## 5. DRAM map

One address space, byte addresses, every region aligned to 4 KiB.

| Region | Start | Size (bytes) |
| ------ | ----- | ------------ |
| Header (first byte: exponent of the embedding) | `0x00000000` | 4,096 |
| Embedding / output | `0x00001000` | 165,306,368 |
| Final norm | `0x09DA7000` | 8,192 |
| Rotary cos and sin | `0x09DA9000` | 2,097,152 |
| Layers 0 to 27 | `0x09FA9000` | 749,256,704 |
| K cache | `0x36A35000` | 234,881,024 |
| V cache | `0x44A35000` | 234,881,024 |
| K scales | `0x52A35000` | 3,670,016 |
| V scales | `0x52DB5000` | 3,670,016 |
| **End** | `0x53135000` | **1,393,774,592** |

- Total: 1.39 GB (1.30 GiB), so addresses inside the image need 31 bits and 2 GB of DRAM is enough.
- The KR260 has 4 GB in two halves of 2 GB. The image goes in the upper half, which starts at
  `0x8_0000_0000`, and Linux keeps the lower half. The accelerator adds this base address, which is set in a [register](#registers).
- Image loaded at start-up (everything before the KV cache): 916,672,512 bytes (917 MB).

### Inside one layer

| Region | Offset in layer | Size (bytes) |
| ------ | --------------- | ------------ |
| Attention norm | `0x0000000` | 8,192 |
| Q | `0x0002000` | 2,228,224 |
| K | `0x0222000` | 1,114,112 |
| V | `0x0332000` | 1,114,112 |
| Q-norm and K-norm (512 bytes each, padded) | `0x0442000` | 4,096 |
| WO | `0x0443000` | 2,228,224 |
| FFN norm | `0x0663000` | 8,192 |
| W1 (gate) | `0x0665000` | 6,684,672 |
| W2 (down) | `0x0CC5000` | 6,684,672 |
| W3 (up) | `0x1325000` | 6,684,672 |
| **Layer stride** | | **26,759,168** |

### KV cache

Order: `[layer][KV head][position][element]`.

| Item | Size |
| ---- | ---- |
| One K or V vector | 128 bytes, 2 beats |
| K for one layer and head, full context | 1 MiB, 16,384 beats |
| K scales for one layer and head, full context | 16 KiB, 256 beats |
| K and V added per token | 57,344 bytes |
| Scales added per token | 896 bytes |
| K and V, full context | 469,762,048 bytes (448 MiB) |
| Scales, full context | 7,340,032 bytes (7 MiB) |

| Context length | K, V and scales |
| -------------- | --------------- |
| 512 | 28.4 MiB |
| 1,024 | 56.9 MiB |
| 2,048 | 113.8 MiB |
| 4,096 | 227.5 MiB |
| 8,192 | 455.0 MiB |

### Order of the values

- Every beat holds its first element in the lowest bits. The first weight of a byte is in its low half.
- Rows of Q and K and the weights of their norms are reordered within each head, so that element `i + 64` follows
  element `i`. Cos and sin alternate, for pairs 0 to 63.
- The beat after the K-norm weights holds the exponents of the layer's 7 matrices, one byte each: Q, K, V, WO, W1, W2, W3.
- A K or V scale is 16 bits: the mantissa in the low 11, the exponent in the high 5.

[`python/image.py`](../python/image.py) writes the complete model in this format (`make image-model`).

### AXI

| Item | Value |
| ---- | ----- |
| Memory ports of the design | 1, shared by weights and KV cache |
| Data width | 512 bits |
| Ports on the KR260 | 4 × 128 bits (HP0 to HP3), at most 64 beats (1 KiB) per request |
| Address width | 32 bits (31 used) |
| Longest burst | **64 beats (4 KiB)** |
| Bursts to read all weights once | 223,142 |

AXI does not allow a burst to cross a 4 KiB boundary, which at 64 bytes per beat means 64 beats, not
256. Matrices are contiguous and aligned, so they are read as consecutive 4 KiB bursts regardless of
where rows start.

`OpenLLM.Board.MemoryPorts` joins the four ports: it cuts each burst into pieces of up to 1 KiB, sends them to the ports
in turn, and puts the data back in order with a buffer of 4 KiB per port. Writes all use port 0.

### Registers

The processor controls the accelerator through 32-bit registers at physical address `0xA000_0000`:

| Offset | Register | Content |
| ------ | -------- | ------- |
| `0x000` | Identification | `0x4F4C4C4D`, "OLLM" |
| `0x004` | Version | 3 |
| `0x008` | Control | Write 1 to start a pass, ignored while busy; write 2 to end the writing on its own after the current pass |
| `0x00C` | Status | Bit 0 busy, 1 finished, 2 read error, 3 write error, 4 news (a token written on its own); write 2 to clear "finished", 16 to clear "news" |
| `0x014` | Position | Of the first token, 0 to 8,191; the others follow |
| `0x018` | Options | Bit 0: compute the candidates; bit 1: then write on its own; bits 12 to 8: number of layers, 28; bits 17 to 16: number of tokens after the first one |
| `0x01C` | Image | Physical address of the model image, divided by 4,096; change it only when not busy |
| `0x020` | Cycles | Clock cycles of the last pass, or of all the writing on its own |
| `0x024` | Beats | Beats of 64 bytes read for the last pass, or for all the writing on its own |
| `0x028` | Limit | Most tokens to write on its own, 0 to 8,192 |
| `0x02C` | Sampling | Bits 15 to 0: 1 / temperature in U8.8; bits 31 to 16: top p in 65,535ths; see "Random choice" in [numerics](qwen3-numerics.md#random-choice-of-the-next-token) |
| `0x030` | Seed | State of the random numbers; writing 0 sets 1 |
| `0x034` | Written | Tokens written on its own since the start |
| `0x038` | Taken | Of those, how many the software has read; the chip waits while 512 are unread |
| `0x040` + 4 *p* | Token *p* | 0 to 151,935; *p* from 0 to 3 |
| `0x050` + 4 *i* | Stop token *i* | Bit 31 valid, bits 17 to 0 token; *i* from 0 to 3 |
| `0x100` + 256 *p* + 8 *i* | Candidate *i* after token *p* | Bit 31 valid, bits 17 to 0 token; best first, *i* from 0 to 19 |
| `0x104` + 256 *p* + 8 *i* | Its logit | Signed, 8 fraction bits |
| `0x800` + 4 (*n* mod 512) | Answer | Token *n* written on its own, counted from 0 |

The interrupt to the processor is the "finished" or the "news" bit. Only a reset clears the error bits.

With bit 1 of Options, the chip goes on after the pass on its own, from the candidates after the last token of the
pass: it chooses a token, puts it in the answer, and runs the model on it at the next position. It ends after a stop
token, at the limit, at the end of the context, or when told to; the last token written has not gone through the model.
"Busy" stays set until then.

The registers are defined once, in `OpenLLM.Board.RegisterMap`. `make interface` exports them, together with the memory
layout, to [`interface/interface.json`](../interface/interface.json), which the Python programs read. A test fails if that
file is out of date.

### Registers of the memory test

`OpenLLM.Board.MemoryTest` is a separate design with the same connections, loaded instead of the model. It fills and reads
the memory through the same four ports and with the same reader as the model. A beat is 64 bytes.

| Offset | Register | Content |
| ------ | -------- | ------- |
| `0x000` | Identification | `0x4D454D54`, "MEMT" |
| `0x004` | Version | 1 |
| `0x008`, `0x00C` | Control, Status | As above |
| `0x010` | Operation | 0 fill, 1 read and compare a range, 2 read K and V as the model does |
| `0x014` | Image | Physical start address, divided by 4,096 |
| `0x018` | First | First beat; for operation 2 the KV head, counted over all layers |
| `0x01C` | Count | Beats, 1 to 4,194,303; for operation 2 the newest position |
| `0x020` | Seed | Of the pattern: word *i* of beat *a* is the seed rotated left by *i*, XOR (64 *a* + *i*) |
| `0x024` | Cycles | Of the last job |
| `0x028` | Delay | Cycles until the first data |
| `0x02C` | Beats | Received |
| `0x030` | Wrong | Beats that differ from the pattern (operation 1) |
| `0x034` | Sum | Of all 32-bit words read, modulo 2³² |
| `0x038` + 4 *p* | Waiting *p* | Cycles in which port *p* had open requests but got no data |

## 6. On-chip buffers

For one position per pass. With four, there are four of each, except for group scales, FIFOs and exponents, and two of the
attention scores and V accumulators, because attention takes two rounds.

| Buffer | Elements × bits | Total bits |
| ------ | --------------- | ---------- |
| Hidden state | 2,048 × 32 | 65,536 |
| Wide results waiting for quantisation | 6,144 × 32 | 196,608 |
| SiLU(gate) | 6,144 × 18 | 110,592 |
| Engine input (read 128 elements per cycle) | 6,144 × 8 | 49,152 |
| Q vectors, all heads (read 128 elements per cycle) | 2,048 × 8 | 16,384 |
| Attention scores, 2 query heads | 2 × 8,192 × 32 | 524,288 |
| Weighted V accumulators, 2 query heads | 2 × 128 × 48 | 12,288 |
| Group scales for one row | 192 × 8 | 1,536 |
| Rotary cos and sin, current position | 128 × 16 | 2,048 |
| Sampling candidates (logit and token) | 20 × 42 | 840 |
| Read FIFO | 512 × 512 | 262,144 |
| Write FIFO | 512 × 512 | 262,144 |
| Matrix exponents | 197 × 8 | 1,576 |
| **Total** | | **1,504,976** (1.5 Mb) |

Sampling only uses the 20 largest logits, so they are kept in a sorted list while the output projection
runs. A buffer for all 151,936 logits would need 75 of the KR260's 144 block RAMs.

## 7. Compute units

| Unit | Size | Work per cycle |
| ---- | ---- | -------------- |
| Shared engine | 128 DSP slices per pair of positions, each 5 × 8 bits twice | See below |
| Group adder trees | 4 trees of 32 inputs per pair, for two sums each | 8 group sums |
| Group scale multipliers | 8 of 16 × 8 bits | 8 |
| V accumulation unit | 128 multipliers, 26 × 8 bits | 64 elements for 2 query heads |
| Vector unit (norms, SiLU, rotary, quantisation) | 4 lanes, 32 bits | 4 elements |
| Softmax exponential | 2 units | 1 score per query head every 2 cycles |

The multipliers are 5 bits wide on one side so that a pair can form an 8 × 8 product from a signed high
half and an unsigned low half.

| Engine mode | Operands per beat | Multipliers used |
| ----------- | ----------------- | ---------------- |
| Weights, one token | 128 INT4 weights × INT8 | 128 of 256 |
| Weights, two positions | 128 INT4 weights × 2 INT8 vectors | 256 of 256 |
| Q·K | 64 INT8 K elements × 2 query heads | 256 of 256 |

The weighted sum of V needs a separate unit because it keeps 128 running sums per query head instead of
adding everything into one.

These are the sizes for one position per pass. Weights read once can serve several tokens: four positions need a second
pair in the engine and a second attention unit, see [four positions per pass](qwen3-results.md#four-positions-per-pass).

### Attention order

For each KV head: read all K vectors and store the scores, then read all V vectors while computing
the exponentials. The largest score is known before the V pass, so nothing has to be rescaled, and both
passes are long sequential reads.

## 8. Work and time per token

Estimates for the KR260: 64-bit DDR4-2400 (19.2 GB/s) at 80% efficiency (15.36 GB/s), and a 240 MHz clock. A
[published design](https://arxiv.org/abs/2502.10659) for the KV260, which has the same FPGA and memory, reports about 84% efficiency at 300 MHz,
without an operating system.

| Work | Amount |
| ---- | ------ |
| Weight multiplications | 1,720,451,072 |
| Q·K multiplications at 8,192 positions | 469,762,048 |
| Weighted V multiplications at 8,192 positions | 469,762,048 |
| Weight beats | 14,281,088 |
| K and V beats at 8,192 positions | 7,340,032 |
| K and V scale beats at 8,192 positions | 114,688 |
| Norm, rotary and embedding lookup beats | 7,765 |

| Step | Time |
| ---- | ---- |
| Read layer weights | 48.7 ms |
| Read output projection | 10.8 ms |
| Read KV cache at 8,192 positions | 31.1 ms |
| Vector work and waiting, not overlapped (**measured**: 19,547 cycles per layer) | 2.3 ms |
| Sampling from 20 candidates, on the ARM processor | Under 0.1 ms |

| Tokens in context | Time per token | Tokens/s |
| ----------------- | -------------- | -------- |
| 0 | 60 ms | 16.6 |
| 1,024 | 64 ms | 15.6 |
| 2,048 | 68 ms | 14.7 |
| 4,096 | 76 ms | 13.2 |
| 8,192 | 91 ms | 10.9 |

With four positions per pass and [guessing](qwen3-results.md#guessing-in-the-software), this becomes about 28 tokens/s with
an empty context and 16 with a full one, at 250 MHz, for answers to maths problems.

### Prompt processing

The output projection and sampling are skipped for all prompt tokens except the last.

| Prompt length | One token at a time | Four at a time |
| ------------- | ------------------- | -------------- |
| 100 | 5 s | 1.4 s |
| 1,000 | 51 s | 15 s |
| 4,000 | 3.8 min | 1.2 min |
| 8,000 | 8.5 min | 2.8 min |

### Thinking mode

Thinking tokens cost the same as any others. Starting from a 200-token prompt, generating 4,000 tokens
takes about 4.6 minutes.

### Clock

| Requirement | Minimum clock |
| ----------- | ------------- |
| Keep up with 15.36 GB/s (80% efficiency) | 240 MHz |
| Keep up with 19.2 GB/s (peak) | 300 MHz |

At 200 MHz the engine would limit speed to about 14 tokens/s with an empty context.

### Other memory systems

Upper limits with an empty context, at 80% efficiency, if the port width and engine are scaled to match.

| Memory | Peak | Tokens/s |
| ------ | ---- | -------- |
| One 64-bit DDR3-1600 | 12.8 GB/s | 11 |
| One 64-bit DDR4-2400 (KR260) | 19.2 GB/s | 16 |
| Two 64-bit DDR3-1600 | 25.6 GB/s | 21 |

## 9. FPGA resources

Measured for the KR260 (XCK26), with four positions per pass. The memory
controller and the host processor are hard blocks outside the programmable logic.

| Block | LUTs | DSPs | BRAM36 | UltraRAM |
| ----- | ---- | ---- | ------ | -------- |
| Complete model: engine, attention, vector unit, INT8 converter, candidates, all their buffers | 36,431 | 601 | 68 | 12 |
| **Complete chip**, with memory ports, registers and the writing on its own | **40,682** | **606** | **69.5** | **12** |
| Available | 117,120 | 1,248 | 144 | 64 |
| Share | 35% | 49% | 48% | 19% |

The blocks were also measured one by one ([results](qwen3-results.md#shared-engine)). For comparison: the published design
uses 78,000 LUTs (67%).

## 10. Test configuration

The tests run the same hardware with smaller dimensions, set by `Shape` in
[`Layout.hs`](../haskell/src/OpenLLM/Transformer/Layout.hs). Only the number of KV heads and the vocabulary
are free. The head dimension stays 128, because the blocks are built for it.

| Parameter | Small | Medium | Qwen3-1.7B |
| --------- | ----- | ------ | ---------- |
| KV heads | 1 | 2 | 8 |
| Query heads | 2 | 4 | 16 |
| Model dimension | 256 | 512 | 2,048 |
| FFN hidden dimension | 768 | 1,536 | 6,144 |
| Vocabulary | 300 | 100 | 151,936 |
| Layers | 3 | 1 | 28 |

Group scales that do not fill a beat are padded, so each row still starts on a new beat.
