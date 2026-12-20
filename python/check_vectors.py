"""Recompute every test vector in plain Python integers, following doc/qwen3-numerics.md.

    python3 check_vectors.py

Written from the document and independent of integer.py, so it checks that the document is complete and
that integer.py never overflows. It only shares the stored tables.
"""
import math
from pathlib import Path

FOLDER = Path(__file__).resolve().parent.parent / "haskell" / "test" / "vectors"


def read(step):
    cases = []
    for block in (FOLDER / f"{step}.txt").read_text().strip().split("\n\n"):
        cases.append({k: [int(v) for v in values.split()]
                      for k, values in (line.split(":") for line in block.splitlines())})
    return cases


def rnd(x, n):
    return (x + (1 << n - 1)) >> n if n > 0 else x << -n


def sat(x, bits=32):
    return max(-(1 << bits - 1), min((1 << bits - 1) - 1, x))


T = read("tables")[0]


def quantise(x, B):
    peak = max(4, max(map(abs, x)))
    e = B + 7 - peak.bit_length()

    def mantissa(e):
        return ((peak << e + 16) + (127 << 15)) // (127 << 16)
    if mantissa(e) >= 1 << B:
        e -= 1
    m = mantissa(e)
    r = (1 << B + 15) // m
    return [max(-127, min(127, rnd(v * r, B + 15 - e))) for v in x], m, e


def multiply(weights, scales, E, x, m, e):
    a = 0
    for g, scale in enumerate(scales):
        a += scale * sum(w * v for w, v in zip(weights[32 * g:32 * g + 32], x[32 * g:32 * g + 32]))
    return sat(rnd(a * m, e - E))


def rmsnorm(x, weight):
    n = len(x)
    s = sum(rnd(v * v, 10) for v in x) + {2048: 8590, 128: 537}[n]
    p = s.bit_length() - 22 - int(math.log2(n))
    odd = p % 2
    down = s.bit_length() - 19
    top = s >> down if down > 0 else s << -down
    index, rest = (top >> 10) & 255, top & 1023
    table = T["rsqrt_1_to_2"] if odd else T["rsqrt_2_to_4"]
    y = table[index] - rnd((table[index] - table[index + 1]) * rest, 10)
    return [sat(rnd(sat(rnd(v * y, 8 + (p - 2 + odd) // 2)) * w, 29)) for v, w in zip(x, weight)]


def silu(x):
    if x < -(16 << 16):
        return 0
    if x >= 16 << 16:
        return sat(rnd(x, 8), 18)
    place = x + (16 << 16)
    index, rest = place >> 12, place & 4095
    y0, y1 = T["silu"][index], T["silu"][index + 1]
    return sat(rnd(y0 * 4096 + (y1 - y0) * rest, 16), 18)


def exponential(d):
    t = rnd(d * 94548, 14)
    index, rest = (t >> 10) & 255, t & 1023
    y0, y1 = T["exp2"][index], T["exp2"][index + 1]
    return rnd(y0 - rnd((y0 - y1) * rest, 10), 3 + (t >> 18))


def rotary(x, cos, sin):
    a, b = x[:64], x[64:]
    return ([sat(rnd(p * c - q * s, 14)) for p, q, c, s in zip(a, b, cos, sin)]
            + [sat(rnd(q * c + p * s, 14)) for p, q, c, s in zip(a, b, cos, sin)])


def attention(c):
    rows = lambda flat: [flat[i:i + 128] for i in range(0, len(flat), 128)]
    mq = rnd(c["q_mantissa"][0] * 46341, 16)
    eq = c["q_exponent"][0]
    scores = [sat(rnd(sum(a * b for a, b in zip(c["q"], k)) * mq * mk, eq + ek + 19))
              for k, mk, ek in zip(rows(c["k"]), c["k_mantissa"], c["k_exponent"])]
    e = [exponential(max(scores) - s) for s in scores]
    w = [min(rnd(p * mv, 16 + ev), (1 << 26) - 1) for p, mv, ev in zip(e, c["v_mantissa"], c["v_exponent"])]
    div = sum(e)
    g = div.bit_length() - 18
    r = (1 << 35) // rnd(div, g)
    return [sat(rnd(rnd(sum(a * b for a, b in zip(w, column)), g) * r, 19)) for column in zip(*rows(c["v"]))]


def main():
    wrong = 0

    def report(step, results):
        nonlocal wrong
        bad = sum(a != b for a, b in results)
        wrong += bad
        print(f"{step:<12} {len(results)} cases, {bad} wrong")
    report("quantise", [(quantise(c["x"], c["mantissa_bits"][0]), (c["q"], c["mantissa"][0], c["exponent"][0]))
                        for c in read("quantise")])
    report("multiply", [(multiply(c["weights"], c["scales"], c["matrix_exponent"][0], c["x"], c["mantissa"][0],
                                  c["exponent"][0]), c["y"][0]) for c in read("multiply")])
    report("embedding", [([rnd(w * c["scales"][i // 32], -c["matrix_exponent"][0] - 16)
                           for i, w in enumerate(c["weights"])], c["y"]) for c in read("embedding")])
    report("rmsnorm", [(rmsnorm(c["x"], c["weight"]), c["y"]) for c in read("rmsnorm")])
    report("silu", [(silu(x), y) for c in read("silu") for x, y in zip(c["x"], c["y"])])
    report("exponential", [(exponential(x), y) for c in read("exponential") for x, y in zip(c["distance"], c["y"])])
    report("rotary", [(rotary(c["x"], c["cos"], c["sin"]), c["y"]) for c in read("rotary")])
    report("attention", [(attention(c), c["y"]) for c in read("attention")])
    raise SystemExit(wrong > 0)


if __name__ == "__main__":
    main()
