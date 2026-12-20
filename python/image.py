"""Write the complete quantised model as the hardware reads it from DRAM (plan step 4a).

    uv run python image.py

The file is copied to the start of the accelerator's memory. Addresses and formats: doc/qwen3-sizes.md.
"""
import numpy as np

from common import DATA
from integer import HEAD, LAYERS, Integer

IMAGE = DATA / "image" / "model.bin"
EMBEDDING, FINAL_NORM, ROTARY, LAYERS_AT, LAYER_STRIDE = 0x1000, 0x09DA7000, 0x09DA9000, 0x09FA9000, 26_759_168
SIZE = 0x36A35000
MATRICES = dict(q="self_attn.q_proj", k="self_attn.k_proj", v="self_attn.v_proj", o="self_attn.o_proj",
                gate="mlp.gate_proj", down="mlp.down_proj", up="mlp.up_proj")
OFFSETS = dict(attention_norm=0, q=0x2000, k=0x222000, v=0x332000, head_norms=0x442000, o=0x443000,
               feed_norm=0x663000, gate=0x665000, down=0xCC5000, up=0x1325000)


def paired(x):
    """Put element i + 64 of each head after element i, along the first axis."""
    heads = x.reshape(-1, 2, HEAD // 2, *x.shape[1:])
    return np.swapaxes(heads, 1, 2).reshape(x.shape)


def matrix(weights, scales):
    """Each row: its group scales, then two weights per byte, the first in the low half."""
    low = weights.astype(np.uint8) & 15
    return np.concatenate((scales, low[:, 0::2] | low[:, 1::2] << 4), 1)


def parts(model):
    """Address and content of everything before the KV cache."""
    weights, scales, exponent = model.matrices["model.embed_tokens.weight"]
    yield 0, np.array([exponent], np.int8)
    yield EMBEDDING, matrix(weights.numpy(), scales.numpy())
    yield FINAL_NORM, model.norms["model.norm.weight"].numpy().astype("<i4")
    yield ROTARY, np.stack((model.cos.numpy(), model.sin.numpy()), -1).astype("<i2")
    for i in range(LAYERS):
        at, name = LAYERS_AT + i * LAYER_STRIDE, f"model.layers.{i}."
        for key, matrix_name in MATRICES.items():
            weights, scales, _ = model.matrices[name + matrix_name + ".weight"]
            weights, scales = weights.numpy(), scales.numpy()
            yield at + OFFSETS[key], matrix(*((paired(weights), paired(scales)) if key in "qk" else (weights, scales)))
        norms = {k: model.norms[f"{name}{k}.weight"].numpy().astype("<i4") for k in
                 ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")}
        yield at + OFFSETS["attention_norm"], norms["input_layernorm"]
        yield at + OFFSETS["feed_norm"], norms["post_attention_layernorm"]
        yield at + OFFSETS["head_norms"], np.concatenate((paired(norms["self_attn.q_norm"]),
                                                          paired(norms["self_attn.k_norm"])))
        yield at + OFFSETS["head_norms"] + 1024, np.array(
            [model.matrices[name + m + ".weight"][2] for m in MATRICES.values()], np.int8)


def main():
    IMAGE.parent.mkdir(parents=True, exist_ok=True)
    temporary = IMAGE.with_suffix(".part")
    end = 0
    with open(temporary, "wb") as f:
        f.truncate(SIZE)
        for at, values in sorted(parts(Integer(device="cpu")), key=lambda part: part[0]):
            data = values.tobytes()
            assert end <= at and at + len(data) <= SIZE, "parts overlap"
            f.seek(at)
            f.write(data)
            end = at + len(data)
    temporary.rename(IMAGE)
    print(f"{IMAGE}: {SIZE:,} bytes")


if __name__ == "__main__":
    main()
