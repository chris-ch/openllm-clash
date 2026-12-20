"""Write the DRAM content of one real layer, and what the hardware must compute with it (for `make check-layer`).

    uv run python layer_vectors.py

The layer gets the last token of a short text. K and V of the earlier tokens are already in DRAM.
Addresses and formats: doc/qwen3-sizes.md. Runs on the CPU.
"""
import numpy as np
import torch
from transformers import AutoTokenizer

from common import DATA, ORIGINAL
from integer import DIM, HEAD, KV_HEADS, Integer
from vectors import LAYER, LONG_TEXT

OUT = DATA.parent / "temp" / "layer"
ROTARY, LAYERS_AT, LAYER_STRIDE = 0x09DA9000, 0x09FA9000, 26_759_168
KEYS, VALUES, KEY_SCALES, VALUE_SCALES = 0x36A35000, 0x44A35000, 0x52A35000, 0x52DB5000
MATRICES = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj",
                gate="mlp.gate_proj", down="mlp.down_proj", up="mlp.up_proj")
OFFSETS = dict(attention_norm=0, q=0x2000, k=0x222000, v=0x332000, head_norms=0x442000, o=0x443000,
               feed_norm=0x663000, gate=0x665000, down=0xCC5000, up=0x1325000)


def paired(x):
    """Put element i + 64 of each head after element i, along the first axis."""
    heads = x.reshape(-1, 2, HEAD // 2, *x.shape[1:])
    return np.swapaxes(heads, 1, 2).reshape(x.shape)


def matrix(weights, scales):
    """Each row: its group scales padded to whole beats, then two weights per byte, the first in the low half."""
    low = weights.astype(np.uint8) & 15
    packed = low[:, 0::2] | low[:, 1::2] << 4
    padding = -scales.shape[1] % 64
    return np.concatenate((np.pad(scales, ((0, 0), (0, padding))), packed), 1).tobytes()


def layer_image(model, i):
    name = f"model.layers.{i}."
    parts = {}
    for key, matrix_name in MATRICES.items():
        weights, scales, _ = model.matrices[name + matrix_name + ".weight"]
        weights, scales = weights.numpy(), scales.numpy()
        parts[key] = matrix(*((paired(weights), paired(scales)) if key in "qk" else (weights, scales)))

    def norm(which):
        return model.norms[name + which + ".weight"].numpy().astype("<i4")
    parts["attention_norm"] = norm("input_layernorm").tobytes()
    parts["feed_norm"] = norm("post_attention_layernorm").tobytes()
    exponents = np.array([model.matrices[name + m + ".weight"][2] for m in MATRICES.values()], np.int8)
    parts["head_norms"] = (paired(norm("self_attn.q_norm")).tobytes() + paired(norm("self_attn.k_norm")).tobytes()
                           + exponents.tobytes())
    image = bytearray(LAYER_STRIDE)
    for key, part in parts.items():
        image[OFFSETS[key]:OFFSETS[key] + len(part)] = part
    return bytes(image)


def cache_image(i, position, cache):
    """Address and bytes of the K and V vectors and scales of one position."""
    for (x, m, e), at, scales_at, reorder in ((cache[0], KEYS, KEY_SCALES, True), (cache[1], VALUES, VALUE_SCALES, False)):
        for head in range(KV_HEADS):
            block = i * KV_HEADS + head
            v = x[position, head].numpy().astype(np.int8)
            yield at + (block * 8192 + position) * 128, (paired(v) if reorder else v).tobytes()
            scale = int(m[position, head, 0]) | (int(e[position, head, 0]) & 31) << 11
            yield scales_at + (block * 8192 + position) * 2, scale.to_bytes(2, "little")


def write_beats(name, pieces):
    """Lines of address and content in hexadecimal, for every beat that is touched."""
    beats = {}
    for at, data in pieces:
        for k, byte in enumerate(data):
            beats.setdefault((at + k) // 64, bytearray(64))[(at + k) % 64] = byte
    (OUT / name).write_text("".join(f"{a:x} {bytes(reversed(b)).hex()}\n" for a, b in sorted(beats.items())))


def write_hidden(name, x):
    (OUT / name).write_text("".join(f"{v & 0xffffffff:08x}\n" for v in x.tolist()))


@torch.inference_mode()
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = Integer(device="cpu")
    tokens = AutoTokenizer.from_pretrained(ORIGINAL)(LONG_TEXT, return_tensors="pt").input_ids[0]
    x = model.embed(tokens)
    for i in range(LAYER):
        x = model.layer(i, x, 0, {})
    cache = {}
    y = model.layer(LAYER, x, 0, cache)
    cache = cache[LAYER]
    last = len(tokens) - 1
    assert x.shape[1] == DIM

    image = layer_image(model, LAYER)
    with open(OUT / "layer.hex", "w") as f:
        for at in range(0, len(image), 64):
            f.write(image[at:at + 64][::-1].hex() + "\n")
    angles = np.stack((model.cos[last].numpy(), model.sin[last].numpy()), 1).astype("<i2").tobytes()
    write_beats("other.hex", [(ROTARY + last * 256, angles)]
                + [piece for p in range(last) for piece in cache_image(LAYER, p, cache)])
    write_beats("written.hex", [piece for p in range(last // 32 * 32, last + 1) for piece in cache_image(LAYER, p, cache)
                                if p == last or len(piece[1]) == 2])
    write_hidden("input.hex", x[last])
    write_hidden("expected.hex", y[last])
    (OUT / "settings.svh").write_text(
        f"localparam LAYER = {LAYER}, POSITION = {last}, LAYER_AT = {(LAYERS_AT + LAYER * LAYER_STRIDE) // 64}, "
        f"LAYER_BEATS = {LAYER_STRIDE // 64};\n")
    print(f"layer {LAYER}, position {last}: written to {OUT}")


if __name__ == "__main__":
    main()
