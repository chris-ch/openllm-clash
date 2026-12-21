# Qwen3-1.7B number formats and arithmetic

The exact arithmetic of the design, for whoever writes or checks the RTL. The reference implementation is
[`python/integer.py`](../python/integer.py): the RTL must produce the same integers, bit for bit. If this page
and the code disagree, the code is right and this page needs fixing. Test results are in
[qwen3-results.md](qwen3-results.md#exact-integer-model).

## Conventions

- **S16.16** means signed, with 16 integer bits (sign included) and 16 fraction bits. **U** means unsigned.
- **round(x, n)** is `(x + 2^(n-1)) >> n` with an arithmetic shift: rounding half up. For n ≤ 0 it is a left
  shift by -n.
- **Division** is integer division rounded down.
- **Saturation:** conversions to a narrower format clip to its limits, and raise a flag in simulation.
- **length(x)** is the number of bits of x without leading zeros.
- Interpolation uses 256 steps per table unless stated otherwise.

## Formats

| Value | Format | Bits |
| ----- | ------ | ---- |
| Weight | -8 to 7 | 4 |
| Weight group scale | 1 to 255 | 8 |
| Matrix exponent `E` | Signed | 8 |
| Hidden state, projection results, norm outputs, scores | S16.16 | 32 |
| Activation, Q, K, V | -127 to 127 | 8 |
| Activation and Q scale | Mantissa `m` of 16 bits, exponent `e` | 24 |
| K and V scale | Mantissa of 11 bits, exponent of 5 bits (-15 to 15) | 16 |
| Norm weight | S12.20 | 32 |
| Normalised value inside RMSNorm | S7.25 | 32 |
| SiLU(gate) | S10.8 | 18 |
| Rotary cos and sin | S2.14 | 16 |
| Softmax exponential | U1.17 | 18 |
| Exponential × V scale | U9.17 | 26 |
| Logit of a sampling candidate | S16.8 | 24 |

## Steps

### Quantise a vector to INT8

For a vector `x` in S16.16, with `B` mantissa bits (16 for activations and Q, 11 for K and V):

1. `peak` = largest |x|, at least 4.
2. `e = B + 7 - length(peak)`.
3. `m = (peak × 2^(e+16) + 127 × 2^15) / (127 × 2^16)`. If `m ≥ 2^B`, subtract 1 from `e` and repeat this step.
4. `r = 2^(B+15) / m`, one division per vector.
5. `q = round(x × r, B + 15 - e)`, clipped to ±127.

The value of `x` is then about `q × m / 2^e`, in units of 2^-16.

### Matrix product

1. Each group of 32: sum of weight × activation (16 bits), times the group scale (24 bits).
2. The row sum `a` adds all groups (32 bits). It cannot overflow.
3. Result in S16.16: `round(a × m, e - E)`. Logits in S16.8: `round(a × m, e - E + 8)`.

The embedding lookup is `round(weight × scale, -E - 16)`.

### RMSNorm

For `n` elements, 2,048 or 128:

1. `s = sum of round(x², 10)` + `c`, in U42.22. `c` is the epsilon 10^-6 × n: 8,590 for 2,048 and 537 for 128.
2. `p = length(s) - 22 - log2(n)`, and `odd = p mod 2`.
3. Take the leading 19 bits of `s`: a one, 8 index bits and 10 interpolation bits.
4. `y` = 1/√ from a table in 17 fraction bits. One table covers mantissas from 1 to 2 (`odd = 1`), the other from 2
   to 4 (`odd = 0`). Interpolate: `y0 - round((y0 - y1) × rest, 10)`.
5. `u = round(x × y, 8 + (p - 2 + odd) / 2)`, S7.25.
6. Result: `round(u × weight, 29)`, S16.16.

### SiLU

Table of x × sigmoid(x) from -16 to 16 in 512 steps of 1/16, S6.12, with interpolation over the 12 bits below the
index: `round(y0 × 4096 + (y1 - y0) × rest, 16)`. Below -16 the result is 0; from 16 up it is `round(x, 8)`.
The product with the up projection is `round(gate × up, 8)`, S16.16.

### Rotary encoding

`round(a × cos - b × sin, 14)` and `round(b × cos + a × sin, 14)`, where `a` is element i and `b` element i + 64.
The DRAM image reorders rows so that these pairs are adjacent, which does not change the results.

### Attention, for one query head

1. `mq = round(m of Q × 46341, 16)`. This includes 1/√128 = 46341 / 2^19.
2. Score of each position: `round((q·k) × mq × mk, eq + ek + 19)`, S16.16.
3. `d` = largest score minus score. `t = round(d × 94548, 14)`, which is d × log2(e) with 18 fraction bits.
4. Exponential: 2^-fraction from a table with 20 fraction bits, interpolated with `y0 - round((y0 - y1) × rest, 10)`,
   then `round(·, 3 + integer part of t)`. This is U1.17, and 0 for distant scores.
5. `w = round(exponential × mv, 16 + ev)`, U9.17: 26 bits, so `w × v` fits one DSP slice.
6. `total = sum of w × v` per element (48 bits), and `div` = sum of the exponentials.
7. `g = length(div) - 18`, `r = 2^35 / round(div, g)`, one division per head.
8. Result: `round(round(total, g) × r, 19)`, S16.16.

### Random choice of the next token

When the chip writes on its own (`OpenLLM.Sampler`), and the same in the software (`host/sampler.py`), so that a seed
gives the same text either way. The chip offers the 20 best candidates, best first, with logits in S16.8.

1. The settings are `s`, 1 / temperature in U8.8, and `p`, top p in 65,535ths. If `s` or `p` is 0, or there is only one
   candidate, take the best one.
2. Weight of each candidate: `w = exponential(min(2^20 - 1, (best logit - logit) × s))`, steps 3 and 4 above, U1.17.
   The best one weighs 2^17; a distance of 2^20 - 1 or more weighs 0.
3. `total` = sum of the weights. Keep a candidate while the weights before it, times 65,535, are less than `p × total`.
   `kept` = sum of the weights kept.
4. Random numbers: xorshift32 (`x ^= x << 13; x ^= x >> 17; x ^= x << 5`), one step for every choice, also for the
   best one. `r` = the upper 16 bits after the step.
5. `target = (r × kept) >> 16`. Take the first candidate whose weight, added to those before it, is more than `target`.

The software spreads its seed over all 32 bits before it gives it to the chip, because the first numbers after a small
state are small. The chip takes about 80 cycles per choice, one weight at a time through one exponential unit.

## Divisions

Three per use, none per element, so one slow sequential divider can serve them all: the scale `m` (by the constant
127 × 2^16), the reciprocal `r` of a scale, and the reciprocal of the softmax sum.

## Tables

| Table | Entries × bits |
| ----- | -------------- |
| 1/√x, two halves | 2 × 257 × 18 |
| 2^-x | 257 × 21 |
| SiLU | 513 × 18 |
| Rotary cos and sin | In DRAM |

Each table stores one extra entry for the interpolation at its end.

## Test vectors

`make vectors` writes inputs and expected outputs of every step to
[`haskell/test/vectors/`](../haskell/test/vectors/), one file per step. Each line is one named list of decimal integers:
`name: value value …`. The inputs come from the real model, plus edge cases.
