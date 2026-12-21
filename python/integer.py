"""Qwen3-1.7B in the integer arithmetic of the FPGA, bit for bit (plan step 1d).

Every tensor holds integers. A comment such as S16.16 gives the integer and fraction bits of the value
they stand for. Rounding is always "add half, shift right"; conversions saturate.

    uv run python integer.py                     perplexity
    uv run python integer.py --exact softmax     the same with that step computed without rounding inside
    uv run python integer.py --check             self-checks, no test text

Sums of products run as float32 or float64 on the GPU, split so that no partial sum can exceed the range
in which floats hold every integer. They are therefore exact.
"""
import argparse
import math
import time

import torch
from safetensors import safe_open

from common import DATA, ORIGINAL, wikitext

LAYERS, HEADS, KV_HEADS, HEAD, DIM = 28, 16, 8, 128, 2048
STEPS = ("quantise", "rmsnorm", "silu", "softmax", "rotary", "kvscale")
KV_BITS = 11         # mantissa of the K and V scales; 5 exponent bits fill the 16-bit word
EXP_FRACTION = 17    # fraction bits of the softmax exponentials


def shift(x, bits):
    """x / 2**bits, rounded half up. Negative `bits` shift left."""
    if isinstance(bits, int):
        return (x + (1 << bits - 1)) >> bits if bits > 0 else x << -bits
    right = bits.clamp(0, 62)
    half = torch.where(right > 0, 1 << (right - 1).clamp_min(0), 0)
    return torch.where(bits > 0, (x + half) >> right, x << (-bits).clamp(0, 62))


def saturate(x, bits, counts=None, name=""):
    top = 2 ** (bits - 1)
    if counts is not None:
        counts[name] = counts.get(name, 0) + ((x >= top) | (x < -top)).sum()
    return x.clamp(-top, top - 1)


def bit_length(x):
    return torch.frexp(x.double())[1].long()


def rounded(x):
    return (x + 0.5).floor().long()


class Integer:
    def __init__(self, weights="gptq-32", exact=(), device="cuda"):
        self.exact, self.device, self.saturated = set(exact), device, {}
        self.matrices, self.norms = {}, {}
        with safe_open(DATA / "quantized" / weights / "weights.safetensors", "pt") as f:
            for name in {k.rsplit(".", 1)[0] for k in f.keys()}:
                scales = f.get_tensor(name + ".scales")
                exponent = math.ceil(math.log2(scales.max().item() / 255))
                coded = (scales / 2.0 ** exponent).round().clamp(1, 255).to(torch.uint8)
                self.matrices[name] = (f.get_tensor(name + ".integers").to(torch.int8).to(device),
                                       coded.to(device), exponent)
        for path in sorted(ORIGINAL.glob("*.safetensors")):
            with safe_open(path, "pt") as f:
                for name in f.keys():
                    if "norm" in name:
                        self.norms[name] = rounded(f.get_tensor(name).double() * 2 ** 20).to(device)  # S12.20
        self.tables()

    def tables(self):
        d = self.device
        steps = torch.arange(257, dtype=torch.float64, device=d) / 256
        self.rsqrt = torch.stack([rounded(2 ** 17 / (1 + steps).sqrt()),        # 1 to 2
                                  rounded(2 ** 17 / (2 + 2 * steps).sqrt())])   # 2 to 4
        self.exp2 = rounded(2.0 ** (20 - steps))
        # All results of exponential() up to a distance of 16, where it has long reached 0.
        self.exp_table = self.exponential(torch.arange(2 ** 20, device=d)).double()
        assert self.exp_table[-1] == 0
        x = torch.arange(513, dtype=torch.float64, device=d) / 16 - 16
        self.silu_table = rounded(x * x.sigmoid() * 2 ** 12)                    # S6.12
        speed = 1e6 ** (-torch.arange(64, dtype=torch.float64, device=d) / 64)
        angle = torch.arange(8192, dtype=torch.float64, device=d)[:, None] * speed
        self.cos, self.sin = rounded(angle.cos() * 2 ** 14), rounded(angle.sin() * 2 ** 14)  # S2.14
        self.angle = angle

    # --- steps -----------------------------------------------------------------------------------

    def quantise(self, x, bits=16):
        """x (S16.16) -> INT8, scale mantissa and exponent: x is about q * mantissa / 2**exponent."""
        peak = x.abs().amax(-1, keepdim=True).clamp_min(4)
        exponent = bits + 7 - bit_length(peak)

        def mantissa(e):
            return ((peak << (e + 16)) + (127 << 15)) // (127 << 16)
        exponent = exponent - (mantissa(exponent) >= 2 ** bits).long()
        m = mantissa(exponent)
        if "quantise" in self.exact:
            return rounded(x.double() * 127 / peak).clamp(-127, 127), m, exponent
        reciprocal = 2 ** (bits + 15) // m
        return shift(x * reciprocal, bits + 15 - exponent).clamp(-127, 127), m, exponent

    def multiply(self, name, a, fraction=16, rows=None):
        """Matrix times INT8 vectors, as the shared engine does it. Returns S16.16 (or `fraction`)."""
        weights, scales, matrix_exponent = self.matrices[name]
        q, m, e = a
        if rows is not None:
            weights, scales = weights[rows], scales[rows]
        columns = weights.shape[1]
        total = 0
        for c in range(0, columns, 2048):  # |sum| < 2**24 for 2,048 columns in each half below
            scaled = (weights[:, c:c + 2048].short().unflatten(1, (-1, 32))
                      * scales[:, c // 32:(c + 2048) // 32, None].short()).flatten(1)
            low = ((scaled + 16) & 31) - 16
            high = (scaled - low) >> 5
            part = q[..., c:c + 2048].float()
            total = total + ((part @ high.float().T).long() << 5) + (part @ low.float().T).long()
        return saturate(shift(total * m, e - matrix_exponent + 16 - fraction), 16 + fraction,
                        self.saturated, "projection")

    def rmsnorm(self, x, name):
        weight, n = self.norms[name], x.shape[-1]
        log_n = n.bit_length() - 1
        if "rmsnorm" in self.exact:
            v = x.double() / 2 ** 16
            v = v / (v.square().mean(-1, keepdim=True) + 1e-6).sqrt() * weight / 2 ** 20
            return rounded(v * 2 ** 16)
        total = ((x * x + 512) >> 10).sum(-1, keepdim=True) + round(1e-6 * n * 2 ** 22)  # U42.22
        length = bit_length(total)
        exponent = length - 22 - log_n             # mean square = fraction (0.5 to 1) * 2**exponent
        odd = exponent & 1
        top = shift_down(total, length - 19)       # leading one, 8 index bits, 10 interpolation bits
        index, rest = (top >> 10) & 255, top & 1023
        table = self.rsqrt[1 - odd, index]
        following = self.rsqrt[1 - odd, index + 1]
        y = table - (((table - following) * rest + 512) >> 10)
        half = (exponent - 2 + odd) >> 1
        unit = saturate(shift(x * y, 8 + half), 32)                                    # S7.25
        return saturate(shift(unit * weight, 29), 32, self.saturated, "norm")          # S16.16

    def silu(self, x):
        """S16.16 -> S10.8"""
        if "silu" in self.exact:
            v = x.double() / 2 ** 16
            return saturate(rounded(v * v.sigmoid() * 2 ** 8), 18, self.saturated, "silu")
        limit = 16 << 16
        place = (x + limit).clamp(0, 2 * limit - 1)
        index, rest = place >> 12, place & 4095
        a, b = self.silu_table[index], self.silu_table[index + 1]
        y = shift((a << 12) + (b - a) * rest, 16)
        y = torch.where(x >= limit, shift(x, 8), torch.where(x < -limit, 0, y))
        return saturate(y, 18, self.saturated, "silu")

    def rotate(self, x, first):
        """x: positions, heads, 128. Pairs element i with i + 64."""
        a, b = x[..., :64], x[..., 64:]
        span = slice(first, first + x.shape[0])
        if "rotary" in self.exact:
            c, s = self.angle[span, None].cos(), self.angle[span, None].sin()
            return torch.cat((rounded(a * c - b * s), rounded(b * c + a * s)), -1)
        c, s = self.cos[span, None], self.sin[span, None]
        return saturate(shift(torch.cat((a * c - b * s, b * c + a * s), -1), 14), 32)

    def exponential(self, distance):
        """exp(-distance), S16.16 -> U1.f, by table and interpolation."""
        power = shift(distance * 94548, 14)                                            # log2(e), 18 bits
        index, rest = (power >> 10) & 255, power & 1023
        a, b = self.exp2[index], self.exp2[index + 1]
        return shift(a - (((a - b) * rest + 512) >> 10), 20 - EXP_FRACTION + (power >> 18))

    def attend(self, q, k, v, first):
        """One KV head with its two query heads. Returns positions, 2, 128 in S16.16."""
        (q, qm, qe), (k, km, ke), (v, vm, ve) = q, k, v
        q, f, out = q.transpose(0, 1).float(), EXP_FRACTION, []
        k, values = k.float(), v.double()
        # Products stay below 2**53, so float64 computes shift(dots * qm * km, qe + ke + 19) exactly.
        query_scale = (shift(qm * 46341, 16) * 2.0 ** -(qe + 19)).transpose(0, 1)      # 46341 / 2**19 is
        key_scale = (km * 2.0 ** -ke).T                                                # 1 / sqrt(128)
        value_scale = (vm * 2.0 ** (1 - f - ve)).T
        for start in range(0, q.shape[1], 512):
            part = slice(start, min(start + 512, q.shape[1]))
            seen = first + part.stop
            dots = (q[:, part] @ k[:seen].T).double()                                  # below 2**21
            scores = (dots * query_scale[:, part] * key_scale[:, :seen] + 0.5).floor()
            scores = saturate(scores, 32, self.saturated, "score")                     # S16.16
            rows = torch.arange(part.start, part.stop, device=q.device)
            hidden = torch.arange(seen, device=q.device) > first + rows[:, None]
            distance = scores.masked_fill(hidden, -torch.inf).amax(-1, keepdim=True) - scores
            if "softmax" in self.exact:
                w = (-distance / 2 ** 16).exp().masked_fill(hidden, 0)
                total = w @ (values[:seen] * vm[:seen] * 2.0 ** -(ve[:seen] + 16))
                out.append(rounded(total / w.sum(-1, keepdim=True) * 2 ** 16))
                continue
            e = self.exp_table[distance.clamp(0, len(self.exp_table) - 1).int()].masked_fill_(hidden, 0)
            weights = (e * value_scale[:, :seen] + 0.5).floor().clamp_(max=2 ** 26 - 1)  # U9.17
            total = (weights @ values[:seen]).long()                                   # below 2**46
            divisor = e.sum(-1, keepdim=True).long()
            down = bit_length(divisor) - 18
            reciprocal = 2 ** 35 // shift(divisor, down)
            out.append(saturate(shift(shift(total, down) * reciprocal, 36 - f), 32))
        return torch.cat(out, 1).transpose(0, 1)

    def attention(self, i, q, k, v, first, cache):
        """All KV heads of layer i. Adds K and V to the cache. Returns positions, 16, 128 in S16.16."""
        if cache is not None:
            k, v = ([p[0].to(torch.int8), *p[1:]] for p in (k, v))
            if i in cache:
                k, v = ([torch.cat(p) for p in zip(old, new)] for old, new in zip(cache[i], (k, v)))
            cache[i] = k, v
        return torch.cat([self.attend([p[:, 2 * g:2 * g + 2] for p in q], [p[:, g] for p in k],
                                       [p[:, g] for p in v], first) for g in range(KV_HEADS)], 1)

    # --- model -----------------------------------------------------------------------------------

    def embed(self, tokens):
        weights, scales, exponent = self.matrices["model.embed_tokens.weight"]
        scaled = weights[tokens].long() * scales[tokens].long().repeat_interleave(32, -1)
        return shift(scaled, -exponent - 16)

    def layer(self, i, x, first, cache):
        name = f"model.layers.{i}."
        a, n = name + "self_attn.", len(x)
        h = self.quantise(self.rmsnorm(x, name + "input_layernorm.weight"))
        q = self.multiply(a + "q_proj.weight", h).view(n, HEADS, HEAD)
        k = self.multiply(a + "k_proj.weight", h).view(n, KV_HEADS, HEAD)
        v = self.multiply(a + "v_proj.weight", h).view(n, KV_HEADS, HEAD)
        q = self.quantise(self.rotate(self.rmsnorm(q, a + "q_norm.weight"), first))
        bits = 16 if "kvscale" in self.exact else KV_BITS
        k = self.quantise(self.rotate(self.rmsnorm(k, a + "k_norm.weight"), first), bits)
        v = self.quantise(v, bits)
        out = self.attention(i, q, k, v, first, cache)
        out = self.multiply(a + "o_proj.weight", self.quantise(out.flatten(1)))
        x = saturate(x + out, 32, self.saturated, "hidden")
        h = self.quantise(self.rmsnorm(x, name + "post_attention_layernorm.weight"))
        gate = self.silu(self.multiply(name + "mlp.gate_proj.weight", h))
        up = self.multiply(name + "mlp.up_proj.weight", h)
        h = self.quantise(saturate(shift(gate * up, 8), 32, self.saturated, "gated"))
        return saturate(x + self.multiply(name + "mlp.down_proj.weight", h), 32, self.saturated, "hidden")

    @torch.inference_mode()
    def hidden(self, tokens, cache=None):
        """Final INT8 vectors, ready for the output projection."""
        first = len(cache[0][0][0]) if cache else 0
        x = self.embed(tokens.to(self.device))
        for i in range(LAYERS):
            x = self.layer(i, x, first, cache)
        return self.quantise(self.rmsnorm(x, "model.norm.weight"))

    @torch.inference_mode()
    def logits(self, hidden):
        """S16.8, for every row of the vocabulary."""
        rows = len(self.matrices["model.embed_tokens.weight"][0])
        return torch.cat([self.multiply("model.embed_tokens.weight", hidden, 8, slice(r, r + 16384))
                          .to(torch.int32) for r in range(0, rows, 16384)], -1)


def shift_down(x, bits):
    """Shift without rounding, for picking the leading bits."""
    return torch.where(bits > 0, x >> bits.clamp_min(0), x << (-bits).clamp_min(0))


def measure(model, ids, windows, window=2048):
    total = count = 0
    for w in range(windows):
        tokens = ids[w * window:(w + 1) * window].to(model.device)
        hidden = model.hidden(tokens)
        for s in range(0, window - 1, 512):
            stop = min(s + 512, window - 1)
            values = model.logits([p[s:stop] for p in hidden]).float() / 256
            total += torch.nn.functional.cross_entropy(values, tokens[s + 1:stop + 1], reduction="sum").item()
            count += stop - s
    return math.exp(total / count)


def errors(model):
    """Largest error of each step against exact arithmetic, over inputs of every size that occurs."""
    d = model.device
    size = 10.0 ** torch.linspace(-1.5, 4, 2000, dtype=torch.float64, device=d)[:, None]
    x = rounded((torch.randn(2000, 2048, dtype=torch.float64, device=d) * size).clamp(-32000, 32000) * 2 ** 16)

    def both(step, f):
        model.exact = {step}
        exact = f()
        model.exact = set()
        return f(), exact
    q, q_exact = both("quantise", lambda: model.quantise(x)[0])
    print(f"quantise: {100 * (q != q_exact).double().mean():.3f}% of values differ, by at most "
          f"{(q - q_exact).abs().max()}")
    name = "model.layers.5.input_layernorm.weight"
    n, n_exact = both("rmsnorm", lambda: model.rmsnorm(x, name))
    print(f"rmsnorm: largest error {((n - n_exact).abs().amax(-1) / n_exact.abs().amax(-1)).max():.1e} "
          "of the vector's peak")
    s = torch.arange(-40 * 2 ** 16, 40 * 2 ** 16, 7, device=d)
    y, y_exact = both("silu", lambda: model.silu(s))
    print(f"silu: largest error {(y - y_exact).abs().max() / 2 ** 8:.4f}, one step is {2 ** -8:.4f}")
    distance = torch.arange(0, 2 ** 20, device=d)
    e = model.exponential(distance) / 2 ** EXP_FRACTION
    print(f"exponential: largest error {(e - (-distance / 2 ** 16).exp()).abs().max():.1e}, "
          f"one step is {2.0 ** -EXP_FRACTION:.1e}")
    r = x[:, :1024].view(-1, 8, 128) >> 3  # up to 4,000; rotating larger values would saturate
    t, t_exact = both("rotary", lambda: model.rotate(r, 5000))
    print(f"rotary: largest error {((t - t_exact).abs().amax(-1) / r.abs().amax(-1)).max():.1e} "
          "of the vector's peak")


def check(model, tokens):
    """The fast matrix product against plain 64-bit integers, and cached against full processing."""
    torch.manual_seed(0)
    for name in ("model.layers.3.self_attn.q_proj.weight", "model.layers.3.mlp.down_proj.weight"):
        weights, scales, exponent = model.matrices[name]
        q = torch.randint(-127, 128, (3, weights.shape[1]))
        q[0] = 127 * weights[0].cpu().sign()  # close to the worst case for row 0
        m, e = torch.full((3, 1), 40000), torch.full((3, 1), 20)
        plain = (q[:, None] * weights.cpu().long() * scales.cpu().long().repeat_interleave(32, -1)).sum(-1)
        fast = model.multiply(name, [t.to(model.device) for t in (q, m, e)]).cpu()
        print(f"{name}: equal to 64-bit integers:",
              torch.equal(fast, saturate(shift(plain * m, e - exponent), 32)))
    errors(model)
    full = model.logits(model.hidden(tokens))
    cache, parts = {}, []
    for part in tokens.split([len(tokens) - 5, 1, 1, 3]):
        parts.append(model.logits(model.hidden(part, cache)))
    print("cached processing gives identical logits:", torch.equal(full, torch.cat(parts)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--exact", nargs="*", default=[], choices=STEPS)
    parser.add_argument("--windows", type=int, default=40)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(ORIGINAL)(wikitext()[:600_000], return_tensors="pt").input_ids[0]
    model = Integer(exact=args.exact)
    began = time.time()
    if args.check:
        check(model, ids[:300])
    else:
        value = measure(model, ids, args.windows)
        print(f"perplexity {value:.4f} over {args.windows} windows, exact steps: {args.exact or 'none'}, "
              f"{time.time() - began:.0f} s")
        print("saturated values:", {k: int(v) for k, v in model.saturated.items()})
