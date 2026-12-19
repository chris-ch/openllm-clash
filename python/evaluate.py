"""Measure a model: perplexity, thinking-mode accuracy, and reference logits.

    uv run python evaluate.py perplexity
    uv run python evaluate.py thinking --per-set 20
    uv run python evaluate.py logits

Results go to data/results/<name>/. The thinking run is saved after every batch
and resumes where it stopped.
"""
import argparse
import json
import math
import re
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from common import CONTEXT, DATA, ORIGINAL, THINKING_SAMPLING, load, problems, wikitext

INSTRUCTION = "\nPlease reason step by step, and put your final answer within \\boxed{}."
LOGITS_PROMPT = "Explain in two sentences why the sky is blue."


@torch.inference_mode()
def measure_perplexity(model, ids, windows=40, window=2048):
    """Perplexity over separate windows. `ids` is the tokenized text."""
    total, count = 0.0, 0
    for w in range(windows):
        tokens = ids[w * window:(w + 1) * window].to(model.device)[None]
        hidden = model.model(tokens).last_hidden_state[0, :-1]
        # The full logits of a window would need over 1 GB.
        for h, t in zip(hidden.split(256), tokens[0, 1:].split(256)):
            logits = model.lm_head(h).float()
            total += torch.nn.functional.cross_entropy(logits, t, reduction="sum").item()
            count += len(t)
    return math.exp(total / count), count


def perplexity(args, out):
    tokenizer, model = load(args.model)
    ids = tokenizer(wikitext(), return_tensors="pt").input_ids[0]
    value, count = measure_perplexity(model, ids, args.windows, args.window)
    result = dict(perplexity=value, tokens=count,
                  window=args.window, windows=args.windows, text="wikitext-2-raw-v1 test")
    (out / "perplexity.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def final_answer(text):
    """The last \\boxed{} after the thinking block, or None."""
    if "</think>" not in text:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text.split("</think>")[-1])
    return re.sub(r"[\s,$]|\\[!,]", "", boxed[-1]) if boxed else None


def is_correct(given, expected):
    try:
        return given is not None and float(given) == float(expected)
    except ValueError:
        return False


def summarise(rows):
    summary = {}
    for name in sorted({r["id"].split("-")[0] for r in rows}) + ["all"]:
        part = [r for r in rows if name == "all" or r["id"].startswith(name + "-")]
        summary[name] = dict(
            problems=len(part),
            correct=sum(r["correct"] for r in part),
            unfinished=sum(not r["finished"] for r in part),
            mean_tokens=round(sum(r["tokens"] for r in part) / len(part)),
            max_tokens=max(r["tokens"] for r in part),
        )
    return summary


@torch.inference_mode()
def thinking(args, out):
    path = out / "thinking.jsonl"
    rows = [json.loads(line) for line in open(path)] if path.exists() else []
    wanted = [p for p in problems(args.per_set) if args.only in (None, p["id"].split("-")[0])]
    done = {r["id"] for r in rows}
    todo = [dict(p, index=i) for i, p in enumerate(wanted) if p["id"] not in done]
    if todo:
        tokenizer, model = load(args.model)
        stops = set(model.generation_config.eos_token_id)
    queue = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    finished = 0
    while queue:
        batch = queue.pop(0)
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": p["question"] + INSTRUCTION}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True) for p in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        length = inputs.input_ids.shape[1]
        torch.manual_seed(args.seed + batch[0]["index"])
        began = time.time()
        try:
            generated = model.generate(**inputs, max_new_tokens=args.context - length,
                                       **THINKING_SAMPLING)[:, length:].tolist()
        except torch.OutOfMemoryError:
            generated = None
        if generated is None:  # handled outside the except block, which would keep the cache alive
            torch.cuda.empty_cache()
            if len(batch) == 1:
                raise SystemExit("Out of GPU memory with a single problem; close other GPU programs.")
            half = len(batch) // 2
            queue[:0] = [batch[:half], batch[half:]]
            print(f"out of memory, retrying {len(batch)} problems as {half} + {len(batch) - half}",
                  flush=True)
            continue
        seconds = time.time() - began
        with open(path, "a") as f:
            for p, tokens in zip(batch, generated):
                end = next((i for i, t in enumerate(tokens) if t in stops), None)
                text = tokenizer.decode(tokens[:end], skip_special_tokens=False)
                given = final_answer(text)
                row = dict(id=p["id"], expected=p["answer"], given=given,
                           correct=is_correct(given, p["answer"]), finished=end is not None,
                           tokens=len(tokens) if end is None else end, text=text)
                rows.append(row)
                f.write(json.dumps(row) + "\n")
        finished += len(batch)
        print(f"{finished}/{len(todo)}  {seconds:.0f}s  {len(generated[0])} steps  "
              + " ".join(f"{r['id']}:{'ok' if r['correct'] else 'WRONG'}"
                         for r in rows[-len(batch):]), flush=True)
    ids = {p["id"] for p in wanted}
    summary = summarise([r for r in rows if r["id"] in ids])
    name = f"thinking-{args.only}.json" if args.only else "thinking.json"
    (out / name).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


@torch.inference_mode()
def logits(args, out):
    """Full-precision logits for a short fixed prompt, computed in float32 on the CPU."""
    tokenizer, model = load(args.model, device="cpu", dtype=torch.float32)
    text = tokenizer.apply_chat_template([{"role": "user", "content": LOGITS_PROMPT}],
                                         tokenize=False, add_generation_prompt=True)
    ids = tokenizer(text, return_tensors="pt").input_ids
    values = model(ids).logits[0]
    save_file({"input_ids": ids[0], "logits": values}, out / "logits.safetensors")
    print(tuple(values.shape), "next token:", repr(tokenizer.decode(values[-1].argmax())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=["perplexity", "thinking", "logits"])
    parser.add_argument("--model", type=Path, default=ORIGINAL)
    parser.add_argument("--name", help="results folder (default: name of the model folder)")
    parser.add_argument("--windows", type=int, default=40)
    parser.add_argument("--window", type=int, default=2048)
    parser.add_argument("--per-set", type=int, default=20)
    parser.add_argument("--only", choices=["gsm8k", "math500"], help="run one problem set only")
    parser.add_argument("--batch", type=int, default=3, help="3 full contexts fit in 8 GB")
    parser.add_argument("--context", type=int, default=CONTEXT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = DATA / "results" / (args.name or args.model.resolve().name.removesuffix(".json"))
    out.mkdir(parents=True, exist_ok=True)
    {"perplexity": perplexity, "thinking": thinking, "logits": logits}[args.what](args, out)
