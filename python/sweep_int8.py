"""Perplexity with INT8 activations, queries and KV cache on the 4-bit weights (plan step 1c).

    uv run python sweep_int8.py
"""
import time

from common import DATA, load, wikitext
from evaluate import measure_perplexity
from int8 import enable

VARIANTS = {
    "nothing (check)": dict(),
    "KV cache": dict(kv=True),
    "KV cache and queries": dict(kv=True, queries=True),
    "activations, one scale per vector": dict(activations=0),
    "activations, per 256": dict(activations=256),
    "activations, per 32": dict(activations=32),
    "all, one scale per vector": dict(kv=True, queries=True, activations=0),
    "all, per 256": dict(kv=True, queries=True, activations=256),
    "all, per 32": dict(kv=True, queries=True, activations=32),
}

if __name__ == "__main__":
    tokenizer, model = load(DATA / "quantized" / "gptq-32", scales="linear")
    ids = tokenizer(wikitext(), return_tensors="pt").input_ids[0]
    for name, formats in VARIANTS.items():
        began = time.time()
        remove = enable(model, **formats)
        value, _ = measure_perplexity(model, ids)
        remove()
        print(f"{name:36} {value:7.2f}   {time.time() - began:.0f}s", flush=True)
