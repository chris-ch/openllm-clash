"""Write the complete quantised model as the hardware reads it from DRAM (plan step 4a).

    uv run python image.py

The file is copied to the start of the accelerator's memory. Addresses: interface/interface.json. Formats: doc/qwen3-sizes.md.
"""
import json

import numpy as np

from common import DATA
from integer import HEAD, LAYERS, Integer

IMAGE = DATA / "image" / "model.bin"
INTERFACE = json.loads((DATA.parent / "interface" / "interface.json").read_text())  # from the Haskell code
LAYOUT, LAYER = INTERFACE["layout"], INTERFACE["layer"]
SIZE = LAYOUT["keys"]  # the KV cache after it starts empty
MATRICES = dict(query="self_attn.q_proj", key="self_attn.k_proj", value="self_attn.v_proj", output="self_attn.o_proj",
                gate="mlp.gate_proj", down="mlp.down_proj", up="mlp.up_proj")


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
    yield LAYOUT["header"], np.array([exponent], np.int8)
    yield LAYOUT["embedding"], matrix(weights.numpy(), scales.numpy())
    yield LAYOUT["final_norm"], model.norms["model.norm.weight"].numpy().astype("<i4")
    yield LAYOUT["rotary"], np.stack((model.cos.numpy(), model.sin.numpy()), -1).astype("<i2")
    for i in range(LAYERS):
        at, name = LAYOUT["layers"] + i * LAYOUT["layer_stride"], f"model.layers.{i}."
        for key, matrix_name in MATRICES.items():
            weights, scales, _ = model.matrices[name + matrix_name + ".weight"]
            weights, scales = weights.numpy(), scales.numpy()
            yield at + LAYER[key], matrix(*((paired(weights), paired(scales)) if key in ("query", "key") else (weights, scales)))
        norms = {k: model.norms[f"{name}{k}.weight"].numpy().astype("<i4") for k in
                 ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm")}
        yield at + LAYER["attention_norm"], norms["input_layernorm"]
        yield at + LAYER["feed_norm"], norms["post_attention_layernorm"]
        yield at + LAYER["head_norms"], np.concatenate((paired(norms["self_attn.q_norm"]),
                                                          paired(norms["self_attn.k_norm"])))
        yield at + LAYER["head_norms"] + 1024, np.array(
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
