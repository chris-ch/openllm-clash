"""Paths, model loading and test data shared by the scripts."""
import json
import urllib.request
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

DATA = Path(__file__).resolve().parent.parent / "data"
ORIGINAL = DATA / "qwen3-1.7b"
CONTEXT = 8192  # SequenceLength in doc/qwen3-sizes.md

# Sampling settings Qwen recommends for thinking mode. Greedy decoding tends to loop.
THINKING_SAMPLING = dict(do_sample=True, temperature=0.6, top_p=0.95, top_k=20)

HF = "https://huggingface.co/datasets"
SOURCES = {
    "gsm8k.jsonl": "https://raw.githubusercontent.com/openai/grade-school-math/master/"
                   "grade_school_math/data/test.jsonl",
    "math500.jsonl": f"{HF}/HuggingFaceH4/MATH-500/resolve/main/test.jsonl",
    "wikitext2.parquet": f"{HF}/Salesforce/wikitext/resolve/main/"
                         "wikitext-2-raw-v1/test-00000-of-00001.parquet",
}


def load(path=ORIGINAL, device="cuda", dtype=torch.bfloat16, scales="exact"):
    """Load the original model, quantized weights from data/quantized/, or a file from formats/.

    A formats file names the weights and the other number formats to simulate.
    """
    path = Path(path)
    if path.suffix == ".json":
        from int8 import enable
        formats = json.loads(path.read_text())
        source = DATA / "quantized" / formats.pop("weights")
        tokenizer, model = load(source, device, dtype, scales=formats.pop("scales"))
        enable(model, **formats)
        return tokenizer, model
    weights = path / "weights.safetensors"
    source = ORIGINAL if weights.exists() else path
    tokenizer = AutoTokenizer.from_pretrained(source, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(source, dtype=dtype, attn_implementation="sdpa")
    if weights.exists():
        apply_quantized(model, weights, scales)
    return tokenizer, model.to(device).eval()


@torch.no_grad()
def apply_quantized(model, path, encoding):
    """Replace every weight matrix by integers * scales."""
    from quantize import encode_scales
    with safe_open(path, "pt") as f:
        names = {k.rsplit(".", 1)[0] for k in f.keys()}
        params = {n: p for n, p in model.named_parameters() if p.dim() == 2}
        assert names == set(params), names ^ set(params)
        for name, p in params.items():
            integers, scales = f.get_tensor(name + ".integers"), f.get_tensor(name + ".scales")
            scales = encode_scales(scales, encoding)
            group = integers.shape[1] // scales.shape[1]
            p.copy_(integers * scales.repeat_interleave(group, -1))


def fetch(name):
    path = DATA / "eval" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial")
        urllib.request.urlretrieve(SOURCES[name], partial)
        partial.rename(path)
    return path


def wikitext():
    import pyarrow.parquet as pq
    return "".join(pq.read_table(fetch("wikitext2.parquet"))["text"].to_pylist())


def is_integer(text):
    return text.lstrip("-").isdigit()


def problems(per_set):
    """The first `per_set` problems of each set; only those whose answer is an integer."""
    gsm = [json.loads(line) for line in open(fetch("gsm8k.jsonl"))]
    gsm = [(r["question"], r["answer"].split("####")[1].strip().replace(",", "")) for r in gsm]
    math = [json.loads(line) for line in open(fetch("math500.jsonl"))]
    math = [(r["problem"], r["answer"].strip()) for r in math]
    return [
        dict(id=f"{name}-{i}", question=q, answer=a)
        for name, rows in (("gsm8k", gsm), ("math500", math))
        for i, (q, a) in enumerate([r for r in rows if is_integer(r[1])][:per_set])
    ]
