"""Thinking problems on the exact integer model, in as many sessions as needed.

    uv run python integer_thinking.py --hours 9     continue for at most 9 hours
    uv run python integer_thinking.py --status      what is done so far
    uv run python integer_thinking.py --check       same numbers as integer.py, bit for bit

Same problems, sampling settings and result files as evaluate.py, but one answer at a time. The answer in
progress is saved every 100 tokens, so stopping at any moment (also with Ctrl-C) loses less than a minute.
A continued answer is the same as one written without a break: the K and V cache is computed again exactly,
and the random number of a token depends only on the problem and the position.
"""
import argparse
import json
import os
import random
import time

import torch

from common import CONTEXT, DATA, ORIGINAL, THINKING_SAMPLING, problems, wikitext
from evaluate import INSTRUCTION, final_answer, is_correct, summarise
from integer import EXP_FRACTION, HEAD, KV_HEADS, LAYERS, Integer, bit_length, saturate, shift

OUT = DATA / "results" / "integer"
ANSWERS, PROGRESS = OUT / "thinking.jsonl", OUT / "progress.json"


class Writer(Integer):
    """The integer model, rearranged to write one token at a time quickly. The results are identical."""

    def __init__(self):
        super().__init__()
        self.embedding = self.matrices["model.embed_tokens.weight"]
        self.halves = {}
        for name in list(self.matrices):
            weights, scales, exponent = self.matrices[name]
            parts = [], []
            for w, s in zip(weights.split(8192), scales.split(8192)):
                scaled = (w.short().unflatten(1, (-1, 32)) * s[..., None].short()).flatten(1)
                low = ((scaled + 16) & 31) - 16
                parts[0].append(((scaled - low) >> 5).to(torch.int8))      # within -64 to 60
                parts[1].append(low.to(torch.int8))
            self.halves[name] = *(torch.cat(p) for p in parts), exponent
            if weights is not self.embedding[0]:
                self.matrices[name] = None
        shape, d = (LAYERS, KV_HEADS, CONTEXT), self.device
        self.keys = torch.zeros(*shape, HEAD, dtype=torch.float32, device=d)
        self.values = torch.zeros(*shape, HEAD, dtype=torch.int8, device=d)
        self.key_scales = torch.zeros(shape, dtype=torch.float64, device=d)
        self.value_scales = torch.zeros(shape, dtype=torch.float64, device=d)
        self.length = 0
        torch.cuda.empty_cache()

    def multiply(self, name, a, fraction=16, rows=None):
        high, low, matrix_exponent = self.halves[name]
        q, m, e = a
        if rows is not None:
            high, low = high[rows], low[rows]
        total = 0
        for c in range(0, high.shape[1], 2048):
            part = q[..., c:c + 2048].float()
            total = (total + ((part @ high[:, c:c + 2048].float().T).long() << 5)
                     + (part @ low[:, c:c + 2048].float().T).long())
        return saturate(shift(total * m, e - matrix_exponent + 16 - fraction), 16 + fraction,
                        self.saturated, "projection")

    def attention(self, i, q, k, v, first, cache):
        """The same steps as attend(), for all heads together."""
        (q, qm, qe), (k, km, ke), (v, vm, ve), f = q, k, v, EXP_FRACTION
        n, seen = len(q), first + len(q)
        new = slice(first, seen)
        self.keys[i][:, new] = k.transpose(0, 1).float()
        self.values[i][:, new] = v.transpose(0, 1).to(torch.int8)
        self.key_scales[i][:, new] = (km * 2.0 ** -ke)[..., 0].T
        self.value_scales[i][:, new] = (vm * 2.0 ** (1 - f - ve))[..., 0].T

        def heads(x):  # positions, 16, size -> 8, 2 * positions, size
            return x.view(n, KV_HEADS, 2, -1).permute(1, 2, 0, 3).flatten(1, 2)
        dots = (heads(q).float() @ self.keys[i][:, :seen].mT).double()
        query_scale = heads(shift(qm * 46341, 16) * 2.0 ** -(qe + 19))
        scores = (dots * query_scale * self.key_scales[i][:, None, :seen] + 0.5).floor()
        scores = saturate(scores, 32, self.saturated, "score")
        rows = torch.arange(n, device=q.device).repeat(2)
        hidden = torch.arange(seen, device=q.device) > first + rows[:, None]
        distance = scores.masked_fill(hidden, -torch.inf).amax(-1, keepdim=True) - scores
        e = self.exp_table[distance.clamp(0, len(self.exp_table) - 1).int()].masked_fill_(hidden, 0)
        weights = (e * self.value_scales[i][:, None, :seen] + 0.5).floor().clamp_(max=2 ** 26 - 1)
        total = (weights @ self.values[i][:, :seen].double()).long()
        divisor = e.sum(-1, keepdim=True).long()
        down = bit_length(divisor) - 18
        reciprocal = 2 ** 35 // shift(divisor, down)
        out = saturate(shift(shift(total, down) * reciprocal, 36 - f), 32)
        return out.view(KV_HEADS, 2, n, HEAD).permute(2, 0, 1, 3).flatten(1, 2)

    @torch.inference_mode()
    def read(self, tokens):
        """Process tokens after those read before; logits after the last one."""
        for part in torch.as_tensor(tokens).split(128):
            x = self.embed(part.to(self.device))
            for i in range(LAYERS):
                x = self.layer(i, x, self.length, None)
            self.length += len(part)
        return self.logits(self.quantise(self.rmsnorm(x[-1:], "model.norm.weight")))[0]


def choose(logits, drawing):
    """Temperature, then the most likely `top_k`, then `top_p`, as in evaluate.py."""
    best, tokens = logits.topk(THINKING_SAMPLING["top_k"])
    best, tokens = best.double().cpu() / 256, tokens.tolist()
    share = (best / THINKING_SAMPLING["temperature"]).softmax(0).tolist()
    kept, total = [], 0.0
    for p in share:
        if total >= THINKING_SAMPLING["top_p"]:
            break
        kept.append(p)
        total += p
    target = drawing * total
    for token, p in zip(tokens, kept):
        target -= p
        if target < 0:
            return token
    return tokens[len(kept) - 1]


def save(problem, tokens):
    partial = PROGRESS.with_suffix(".partial")
    partial.write_text(json.dumps(dict(id=problem["id"], tokens=tokens)))
    os.replace(partial, PROGRESS)


def write(model, tokenizer, stops, problem, seed, deadline):
    """The answer's tokens and whether it is complete; None if the time is up."""
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": problem["question"] + INSTRUCTION}],
        tokenize=False, add_generation_prompt=True, enable_thinking=True)
    prompt = tokenizer(prompt).input_ids
    saved = json.loads(PROGRESS.read_text()) if PROGRESS.exists() else {}
    tokens = saved["tokens"] if saved.get("id") == problem["id"] else []
    if tokens:
        print(f"{problem['id']}: continuing after {len(tokens)} tokens", flush=True)
    model.length = 0
    logits = model.read(prompt + tokens)
    try:
        while len(prompt) + len(tokens) < CONTEXT:
            if time.time() > deadline:
                return None
            token = choose(logits, random.Random(f"{seed} {problem['id']} {len(tokens)}").random())
            if token in stops:
                return tokens, True
            tokens.append(token)
            if len(tokens) % 100 == 0:
                save(problem, tokens)
            if len(prompt) + len(tokens) < CONTEXT:
                logits = model.read([token])
        return tokens, False
    finally:
        save(problem, tokens)


def wanted_problems():
    """The 140 problems of the other models: first 20 of each set, then 100 more of GSM8K."""
    first = problems(20)
    ids = {p["id"] for p in first}
    return first + [p for p in problems(120) if p["id"].startswith("gsm8k-") and p["id"] not in ids]


def finished_rows():
    return [json.loads(line) for line in open(ANSWERS)] if ANSWERS.exists() else []


def status(rows, wanted):
    print(f"{len(rows)} of {len(wanted)} problems done")
    if PROGRESS.exists():
        saved = json.loads(PROGRESS.read_text())
        if saved["id"] not in {r["id"] for r in rows}:
            print(f"in progress: {saved['id']}, {len(saved['tokens'])} tokens")
    if rows:
        (OUT / "thinking.json").write_text(json.dumps(summarise(rows), indent=2) + "\n")
        for name, part in summarise(rows).items():
            print(f"{name:<8} {part['correct']} of {part['problems']} correct, "
                  f"{part['unfinished']} unfinished, {part['mean_tokens']} tokens on average")


def run(args):
    from transformers import AutoTokenizer, GenerationConfig
    deadline = time.time() + args.hours * 3600
    wanted, rows = wanted_problems(), finished_rows()
    done = {r["id"] for r in rows}
    todo = [p for p in wanted if p["id"] not in done]
    if todo:
        tokenizer = AutoTokenizer.from_pretrained(ORIGINAL)
        stops = set(GenerationConfig.from_pretrained(ORIGINAL).eos_token_id)
        model = Writer()
    for problem in todo:
        began = time.time()
        answer = write(model, tokenizer, stops, problem, args.seed, deadline)
        if answer is None:
            print("time is up; the next run continues here")
            break
        tokens, finished = answer
        text = tokenizer.decode(tokens, skip_special_tokens=False)
        given = final_answer(text)
        row = dict(id=problem["id"], expected=problem["answer"], given=given,
                   correct=is_correct(given, problem["answer"]), finished=finished,
                   tokens=len(tokens), text=text)
        with open(ANSWERS, "a") as f:
            f.write(json.dumps(row) + "\n")
        rows.append(row)
        print(f"{len(rows)}/{len(wanted)}  {problem['id']}: {'ok' if row['correct'] else 'WRONG'}, "
              f"{len(tokens)} tokens, {time.time() - began:.0f} s", flush=True)
    status(rows, wanted)


def check():
    """Blocks and single tokens against integer.py, also at a long context."""
    from transformers import AutoTokenizer
    ids = AutoTokenizer.from_pretrained(ORIGINAL)(wikitext()[:60_000], return_tensors="pt").input_ids[0]
    model, expected = Integer(), []
    lengths = [200, 1, 1, 7, 2800, 1, 5179, 1, 1, 1]
    assert sum(lengths) <= CONTEXT, sum(lengths)
    cache = {}
    for part in ids[:sum(lengths)].split(lengths):
        for piece in part.split(512):
            hidden = model.hidden(piece, cache)
        expected.append(model.logits([p[-1:] for p in hidden])[0].cpu())
    del model, cache, hidden
    torch.cuda.empty_cache()
    model = Writer()
    equal = [torch.equal(model.read(part).cpu(), e)
             for part, e in zip(ids[:sum(lengths)].split(lengths), expected)]
    print(f"identical logits to integer.py: {sum(equal)} of {len(equal)}, up to position {model.length}")
    for start in (100, 2800, 8000):
        model.length = start
        torch.cuda.synchronize()
        began = time.time()
        for token in ids[start:start + 20].tolist():
            choose(model.read([token]), 0.5)
        print(f"{(time.time() - began) / 20 * 1000:.0f} ms per token at position {start}")
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GiB")
    if not all(equal):
        raise SystemExit("The results differ.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--hours", type=float, default=9)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.check:
        check()
    elif args.status:
        status(finished_rows(), wanted_problems())
    else:
        try:
            run(args)
        except KeyboardInterrupt:
            raise SystemExit("\nstopped; the next run continues here")
