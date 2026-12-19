"""Perplexity with the group scales of a quantized model stored in 8 bits (plan step 1b).

    uv run python sweep_scales.py --model ../data/quantized/gptq-32

linear       integer 0-255 times one power of two per matrix (as in doc/qwen3-sizes.md)
linear-free  the same, with any 16-bit multiplier per matrix instead of a power of two
float-E.M    E exponent bits and M mantissa bits, times one power of two per matrix
"""
import argparse
from pathlib import Path

import torch
from safetensors.torch import load_file

from common import DATA, load, wikitext
from evaluate import measure_perplexity
from quantize import encode_scales


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", type=Path, default=DATA / "quantized" / "gptq-32")
    parser.add_argument("--kinds", nargs="+",
                        default=["exact", "linear", "linear-free", "float-3.5", "float-4.4"])
    args = parser.parse_args()
    stored = load_file(args.model / "weights.safetensors")
    tokenizer, model = load()
    ids = tokenizer(wikitext(), return_tensors="pt").input_ids[0]
    params = {n: p for n, p in model.named_parameters() if p.dim() == 2}
    ratios = [(stored[n + ".scales"].max() / stored[n + ".scales"].min()).item() for n in params]
    print(f"largest / smallest scale in a matrix: median {sorted(ratios)[len(ratios) // 2]:.0f}, "
          f"worst {max(ratios):.0f}", flush=True)
    for kind in args.kinds:
        worst = []
        with torch.no_grad():
            for name, p in params.items():
                scales = stored[name + ".scales"].to(p.device)
                coded = encode_scales(scales, kind)
                worst.append(((coded / scales - 1).abs().mean()).item())
                group = p.shape[1] // scales.shape[1]
                for target, q, s in zip(p.split(8192), stored[name + ".integers"].split(8192),
                                        coded.split(8192)):
                    target.copy_(q.to(p.device) * s.repeat_interleave(group, -1))
        value, _ = measure_perplexity(model, ids)
        print(f"{kind:12} perplexity {value:.2f}   mean scale error: typical matrix "
              f"{100 * sorted(worst)[len(worst) // 2]:.2f}%, worst {100 * max(worst):.1f}%", flush=True)
