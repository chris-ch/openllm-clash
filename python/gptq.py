"""Calibrated 4-bit quantization of every weight matrix with GPTQ (plan step 1b).

    uv run python calibration.py                     # once
    uv run python gptq.py --group 32
    uv run python evaluate.py thinking --model ../data/quantized/gptq-32

GPTQ rounds a matrix one column at a time and adjusts the columns still to come so that the
layer's output on the calibration text changes as little as possible.

The result (integers and scales) goes to data/quantized/gptq-<group>/.
"""
import argparse
import json
import time

import torch
from safetensors.torch import load_file, save_file

from calibration import PATH as CALIBRATION
from common import DATA, load, wikitext
from evaluate import measure_perplexity
from quantize import quantize_groups, search_scale

# Matrices in one entry see the same input. Each entry is calibrated with the earlier ones
# already quantized.
STAGES = (
    ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    ("self_attn.o_proj",),
    ("mlp.gate_proj", "mlp.up_proj"),
    ("mlp.down_proj",),
)


def inverse_factor(hessian, damping):
    """Upper Cholesky factor of the inverse Hessian, and the Hessian's diagonal."""
    diagonal = hessian.diagonal().clone()
    damped = hessian.clone()
    damped.diagonal().add_(damping * diagonal.mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    return torch.linalg.cholesky(inverse, upper=True), diagonal


def gptq(weight, factor, importance, group):
    """Quantize one matrix. Returns (integers, scales)."""
    w = weight.float().clone()
    columns = w.shape[1]
    block = max(128, group)
    integers = torch.empty_like(w)
    scales = []
    for start in range(0, columns, block):
        end = min(start + block, columns)
        part = w[:, start:end]
        errors = torch.empty_like(part)
        local = factor[start:end, start:end]
        for i in range(end - start):
            if i % group == 0:
                scale = search_scale(part[:, i:i + group], importance[start + i:start + i + group])
                scales.append(scale)
            column = part[:, i]
            q = (column / scale[:, 0]).round().clamp(-8, 7)
            integers[:, start + i] = q
            error = (column - q * scale[:, 0]) / local[i, i]
            errors[:, i] = error
            part[:, i:] -= error[:, None] * local[i, i:][None]
        w[:, end:] -= errors @ factor[start:end, end:]
    return integers, torch.cat(scales, 1)


@torch.no_grad()
def quantize_model(model, ids, group, damping, embedding):
    """Quantize in place; returns the integers and scales by parameter name."""
    result = {}

    def store(name, target, integers, scales):
        result[name + ".integers"] = integers.to(torch.int8).cpu()
        result[name + ".scales"] = scales.float().cpu()
        target.copy_(integers * scales.repeat_interleave(group, -1))

    # The embedding is also the output matrix, so it can be calibrated on what that layer receives.
    table = model.model.embed_tokens.weight
    if embedding == "gptq":
        size = table.shape[1]
        hessian = torch.zeros(size, size, device=model.device)
        for row in ids:
            x = model.model(row[None].to(model.device), use_cache=False).last_hidden_state
            x = x.float().view(-1, size)
            hessian.addmm_(x.T, x)
        factor, importance = inverse_factor(hessian / ids.numel(), damping)
    for i, rows in enumerate(table.split(8192)):
        if embedding == "gptq":
            integers, scales = gptq(rows, factor, importance, group)
        else:
            integers, scales = quantize_groups(rows, group, embedding)
        store(f"model.embed_tokens.weight.{i}", rows, integers, scales)
    for kind in ("integers", "scales"):
        count = len(table.split(8192))
        result[f"model.embed_tokens.weight.{kind}"] = torch.cat(
            [result.pop(f"model.embed_tokens.weight.{i}.{kind}") for i in range(count)])

    # Capture what the first layer receives.
    layers = model.model.layers
    captured = {}

    class Stop(Exception):
        pass

    def capture(module, args, kwargs):
        captured["hidden"] = args[0] if args else kwargs.pop("hidden_states")
        captured["kwargs"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise Stop

    hook = layers[0].register_forward_pre_hook(capture, with_kwargs=True)
    hidden = []
    for row in ids:
        try:
            model.model(row[None].to(model.device), use_cache=False)
        except Stop:
            hidden.append(captured["hidden"])
    hook.remove()
    kwargs = captured["kwargs"]

    def run(layer, x):
        out = layer(x, **kwargs)
        return out[0] if isinstance(out, tuple) else out

    for index, layer in enumerate(layers):
        began = time.time()
        for stage in STAGES:
            first = layer.get_submodule(stage[0])
            size = first.weight.shape[1]
            hessian = torch.zeros(size, size, device=model.device)

            def accumulate(module, args):
                x = args[0].float().view(-1, size)
                hessian.addmm_(x.T, x)

            hook = first.register_forward_pre_hook(accumulate)
            for x in hidden:
                run(layer, x)
            hook.remove()
            hessian /= len(hidden) * hidden[0].shape[1]
            factor, importance = inverse_factor(hessian, damping)
            for name in stage:
                target = layer.get_submodule(name).weight
                integers, scales = gptq(target, factor, importance, group)
                store(f"model.layers.{index}.{name}.weight", target, integers, scales)
        hidden = [run(layer, x) for x in hidden]
        print(f"layer {index}  {time.time() - began:.1f}s", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--group", type=int, default=32)
    parser.add_argument("--damping", type=float, default=0.01)
    parser.add_argument("--embedding", default="max", choices=["max", "mse", "gptq"])
    parser.add_argument("--samples", type=int, default=10_000, help="calibration pieces to use")
    parser.add_argument("--name")
    args = parser.parse_args()
    tokenizer, model = load()
    ids = load_file(CALIBRATION)["input_ids"][:args.samples]
    began = time.time()
    result = quantize_model(model, ids, args.group, args.damping, args.embedding)
    seconds = time.time() - began
    text = tokenizer(wikitext(), return_tensors="pt").input_ids[0]
    value, _ = measure_perplexity(model, text)
    info = dict(method="gptq", group=args.group, damping=args.damping, embedding=args.embedding,
                calibration_tokens=ids.numel(), perplexity=value)
    out = DATA / "quantized" / (args.name or f"gptq-{args.group}")
    out.mkdir(parents=True, exist_ok=True)
    save_file(result, out / "weights.safetensors")
    (out / "info.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info), f"quantized in {seconds:.0f}s", flush=True)


if __name__ == "__main__":
    main()
