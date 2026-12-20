"""Write inputs and expected outputs of every integer step for the RTL tests (plan step 1d).

    uv run python vectors.py

Runs on the CPU, so it can be used while the GPU is busy. Format: doc/qwen3-numerics.md, "Test vectors".
"""
import torch
from transformers import AutoTokenizer

import integer
from common import DATA, ORIGINAL
from integer import KV_BITS, LAYERS, Integer

OUT = DATA.parent / "haskell" / "test" / "vectors"
TEXT = "The sky is blue because"
LONG_TEXT = ("A train leaves at 9:40 and travels 150 km at 60 km/h. It then waits 25 minutes before "
             "covering the last 80 km at half that speed. When does it arrive?")
LAYER = 2  # the first token gets its huge values here


def write(name, *cases):
    """One file per step; each case is a dict of named tensors."""
    lines = []
    for case in cases:
        for key, value in case.items():
            lines.append(f"{key}: " + " ".join(map(str, torch.as_tensor(value).flatten().tolist())))
        lines.append("")
    (OUT / f"{name}.txt").write_text("\n".join(lines))
    print(f"{name}: {len(cases)} cases")


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = Integer(device="cpu")
    seen = {}

    def spy(name):
        original = getattr(model, name)

        def call(*args, **kwargs):
            result = original(*args, **kwargs)
            seen.setdefault(name, []).append((args, kwargs, result))
            return result
        setattr(model, name, call)
    for name in ("quantise", "rmsnorm", "rotate", "attend", "silu", "multiply"):
        spy(name)
    tokens = AutoTokenizer.from_pretrained(ORIGINAL)(TEXT, return_tensors="pt").input_ids[0]
    x = model.embed(tokens)
    embedded = x[1, :128]
    for i in range(LAYER + 1):
        for calls in seen.values():
            calls.clear()
        x = model.layer(i, x, 0, None)
    del model.quantise, model.rmsnorm, model.silu, model.rotate  # stop recording

    write("tables", dict(rsqrt_1_to_2=model.rsqrt[0], rsqrt_2_to_4=model.rsqrt[1], exp2=model.exp2,
                         silu=model.silu_table, rotary_cos_position_5=model.cos[5],
                         rotary_sin_position_5=model.sin[5]))

    def quantised(v, bits):
        q, m, e = model.quantise(v, bits)
        return dict(mantissa_bits=bits, x=v, q=q, mantissa=m, exponent=e)
    activations = seen["quantise"][0][0][0]
    heads = seen["rotate"][1][2]
    edge = torch.tensor([[0] * 8, [1, -1, 0, 0, 0, 0, 0, 0], [2 ** 31 - 1, -2 ** 31, 5, 0, 1, -1, 2 ** 30, 7],
                         [127, -127, 64, 63, 1, -64, 0, 126], [128, -128, 64, 63, 1, -64, 0, 126]])
    write("quantise", quantised(activations[1], 16), quantised(heads[1, 0], KV_BITS),
          *(quantised(row, b) for row in edge for b in (16, KV_BITS)))

    def normed(v, weight):
        model.norms["test"] = weight
        return dict(x=v, weight=weight, y=model.rmsnorm(v[None], "test")[0])
    (x0, name), _, _ = seen["rmsnorm"][0]
    (q0, q_name), _, _ = seen["rmsnorm"][1]
    ones = torch.full((128,), 2 ** 20)
    write("rmsnorm", normed(x0[0], model.norms[name]), normed(x0[1], model.norms[name]),
          normed(q0[1, 0], model.norms[q_name]), normed(torch.zeros(128, dtype=torch.long), ones),
          normed(torch.arange(128) - 64, ones), normed(torch.full((128,), 2 ** 31 - 1), ones))

    gate = seen["silu"][0][0][0][0, :200]
    edges = torch.tensor([0, 1, -1, 4095, 4096, 4097, -4096, 2 ** 20 - 1, 2 ** 20, -2 ** 20, -2 ** 20 - 1,
                          2 ** 31 - 1, -2 ** 31])
    silu_in = torch.cat((gate, edges, torch.arange(-2 ** 20, 2 ** 20, 20011)))
    write("silu", dict(x=silu_in, y=model.silu(silu_in)))

    distance = torch.cat((torch.arange(0, 2 ** 20, 5003), torch.tensor([0, 1, 2, 45426, 45427, 2 ** 20 - 1])))
    write("exponential", dict(distance=distance, y=model.exponential(distance)))

    r_in, _, r_out = seen["rotate"][0]
    write("rotary", *(dict(position=p, x=r_in[0][p, 1], cos=model.cos[p], sin=model.sin[p], y=r_out[p, 1])
                      for p in (0, 1, 4)))

    (q, k, v, _), _, out = seen["attend"][3]
    last = len(tokens) - 1
    def attention(q, k, v, out, position, head):
        return dict(q=q[0][position, head], q_mantissa=q[1][position, head], q_exponent=q[2][position, head],
                    k=k[0], k_mantissa=k[1], k_exponent=k[2],
                    v=v[0], v_mantissa=v[1], v_exponent=v[2], y=out[position, head])
    short = attention(q, k, v, out, last, 0)
    multiplied = list(seen["multiply"])
    tokens_long = AutoTokenizer.from_pretrained(ORIGINAL)(LONG_TEXT, return_tensors="pt").input_ids[0]
    x = model.embed(tokens_long)
    for i in range(LAYER + 1):
        seen["attend"].clear()
        x = model.layer(i, x, 0, None)
    (q, k, v, _), _, out = seen["attend"][5]
    # The last two cases are the two query heads of one KV head.
    write("attention", short, *(attention(q, k, v, out, len(tokens_long) - 1, h) for h in (0, 1)))

    cases = []
    for (name, a, *rest), _, y in multiplied:
        weights, scales, exponent = model.matrices[name]
        if name.endswith(("q_proj.weight", "down_proj.weight")):
            cases.append(dict(weights=weights[7], scales=scales[7], matrix_exponent=exponent, x=a[0][1],
                              mantissa=a[1][1], exponent=a[2][1], y=y[1, 7]))
    write("multiply", *cases)
    weights, scales, exponent = model.matrices["model.embed_tokens.weight"]
    t = tokens[1]
    write("embedding", dict(weights=weights[t, :128], scales=scales[t, :4], matrix_exponent=exponent, y=embedded))


if __name__ == "__main__":
    main()
