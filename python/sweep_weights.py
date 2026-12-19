"""Perplexity of plain 4-bit rounding for several group sizes (plan step 1b).

    uv run python sweep_weights.py

Variants already in data/results/weights/sweep.jsonl are skipped.
"""
import argparse
import json
import time

import torch

from common import DATA, load, wikitext
from evaluate import measure_perplexity
from quantize import METHODS, fake_quantize, quantizable

parser = argparse.ArgumentParser()
parser.add_argument("--groups", type=int, nargs="+", default=[32, 64, 128, 256])
parser.add_argument("--methods", nargs="+", default=METHODS)
parser.add_argument("--parts", nargs="+", default=["all"], choices=["all", "embedding", "layers"])
args = parser.parse_args()

path = DATA / "results" / "weights" / "sweep.jsonl"
path.parent.mkdir(parents=True, exist_ok=True)
done = {tuple(json.loads(line)["variant"]) for line in open(path)} if path.exists() else set()

tokenizer, model = load()
ids = tokenizer(wikitext(), return_tensors="pt").input_ids[0]
params = quantizable(model)
original = {name: p.detach().cpu().clone() for name, p in params.items()}
print(len(params), "matrices,", sum(p.numel() for p in params.values()), "weights", flush=True)

for part in args.parts:
    for method in args.methods:
        for group in args.groups:
            variant = (part, method, group)
            if variant in done:
                continue
            began, error, power = time.time(), 0.0, 0.0
            with torch.no_grad():
                for name, p in params.items():
                    selected = part == "all" or (part == "embedding") == ("embed" in name)
                    # In slices: the embedding alone has 311 million weights.
                    for target, source in zip(p.split(8192), original[name].split(8192)):
                        w = source.to(p.device)
                        if selected:
                            q = fake_quantize(w, group, method)
                            error += (q.float() - w.float()).square().sum().item()
                            power += w.float().square().sum().item()
                            w = q
                        target.copy_(w)
            value, _ = measure_perplexity(model, ids)
            row = dict(variant=variant, perplexity=value, relative_error=error / power)
            with open(path, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{part:9} {method} {group:4}  perplexity {value:7.2f}  "
                  f"relative error {error / power:.4f}  {time.time() - began:.0f}s", flush=True)
