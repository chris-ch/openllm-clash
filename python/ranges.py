"""Record the range of every intermediate value over full 8,192-token contexts (plan step 1d).

    uv run python ranges.py --model formats/w4a8.json

Largest: the largest magnitude seen, which sets the integer bits.
Vector peaks: the largest magnitude of each vector. The smallest and the median of these peaks show how
many fraction bits are needed for quiet vectors to keep their precision.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import int8
from common import CONTEXT, DATA, load, problems, wikitext

ROOT = DATA.parent
stats = defaultdict(list)  # value name -> (layer, largest, smallest peak, median peak, position)


def record(name, layer, x, first=0):
    """`x` holds vectors in its last dimension and positions in the one before."""
    peaks = x.detach().abs().amax(-1).float()
    by_position = peaks.reshape(-1, peaks.shape[-1]).amax(0)
    stats[name].append((layer, peaks.max().item(), peaks.min().item(), peaks.median().item(),
                        first + by_position.argmax().item()))


def recording_attention(module, query, key, value, mask, **kwargs):
    layer = module.layer_idx
    record("Q after rotation", layer, query)
    record("K after rotation", layer, key)
    q, k = int8.round_blocks(query, 0), int8.round_blocks(key, 0).repeat_interleave(2, 1)
    tokens = q.shape[2]
    largest, spread = 0.0, 0.0
    for start in range(0, tokens, 512):
        rows = torch.arange(start, min(start + 512, tokens), device=q.device)
        scores = (q[:, :, rows] @ k.transpose(2, 3)).float() * kwargs["scaling"]
        hidden = torch.arange(tokens, device=q.device)[None] > rows[:, None]
        low = scores.masked_fill(hidden, torch.inf).amin(-1)
        high = scores.masked_fill(hidden, -torch.inf).amax(-1)
        largest = max(largest, high.abs().max().item(), low.abs().max().item())
        spread = max(spread, (high - low).max().item())
    stats["Attention scores"].append((layer, largest, 0.0, 0.0, -1))
    stats["Score, largest minus smallest"].append((layer, spread, 0.0, 0.0, -1))
    return int8.attention(module, query, key, value, mask, **kwargs)


def watch(model):
    def after(module, name, layer):
        module.register_forward_hook(lambda _m, _a, out: record(name, layer, out))

    def before(module, name, layer):
        module.register_forward_pre_hook(lambda _m, args: record(name, layer, args[0]))

    def norm(module, name, layer):
        def hook(_m, args, out):
            mean_square = args[0].float().square().mean(-1, keepdim=True)
            record(f"{name}: mean square", layer, mean_square)
            record(f"{name}: output", layer, out)
        module.register_forward_hook(hook)

    after(model.model.embed_tokens, "Embedding", 0)
    for i, layer in enumerate(model.model.layers):
        a, f = layer.self_attn, layer.mlp
        before(layer.input_layernorm, "Hidden state before attention", i)
        before(layer.post_attention_layernorm, "Hidden state before FFN", i)
        norm(layer.input_layernorm, "Attention norm", i)
        norm(layer.post_attention_layernorm, "FFN norm", i)
        for name, module in (("Q", a.q_proj), ("K", a.k_proj), ("V", a.v_proj),
                             ("WO", a.o_proj), ("W1 gate", f.gate_proj), ("W3 up", f.up_proj),
                             ("W2 down", f.down_proj), ("SiLU(gate)", f.act_fn)):
            after(module, f"{name} output" if "(" not in name else name, i)
        norm(a.q_norm, "Q-norm", i)
        norm(a.k_norm, "K-norm", i)
        before(a.o_proj, "Attention output, weighted V", i)
        before(f.down_proj, "SiLU(gate) x up", i)
    before(model.model.norm, "Hidden state before final norm", len(model.model.layers))
    norm(model.model.norm, "Final norm", len(model.model.layers))
    ALL_ATTENTION_FUNCTIONS.register("int8", recording_attention)


def texts(tokenizer):
    """Full contexts of different kinds: name -> 8,192 tokens."""
    wiki = tokenizer(wikitext()[:400_000]).input_ids
    yield "encyclopedia", wiki[:CONTEXT]
    questions = {p["id"]: p["question"] for p in problems(200)}
    rows = [json.loads(line) for line in open(DATA / "results" / "w4a8" / "thinking.jsonl")]
    chats = [tokenizer.apply_chat_template([{"role": "user", "content": questions[r["id"]]}],
                                           tokenize=False, add_generation_prompt=True)
             + r["text"] + "<|im_end|>\n" for r in rows]
    for name, prefix in (("thinking, GSM8K", "gsm8k"), ("thinking, MATH-500", "math500")):
        chosen = [c for c, r in zip(chats, rows) if r["id"].startswith(prefix)]
        yield name, tokenizer("".join(chosen[:20])).input_ids[:CONTEXT]
    code = "".join(p.read_text() for p in sorted((ROOT / "haskell" / "project").rglob("*.hs")))
    yield "Haskell code", tokenizer(code[:200_000]).input_ids[:CONTEXT]
    yield "repeated token", [tokenizer("the").input_ids[0]] * CONTEXT


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--model", type=Path, default=ROOT / "python" / "formats" / "w4a8.json")
    args = parser.parse_args()
    tokenizer, model = load(args.model)
    watch(model)
    largest = {}  # value name -> per text
    for name, ids in texts(tokenizer):
        assert len(ids) == CONTEXT, (name, len(ids))
        hidden = model.model(torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state
        for first in range(0, CONTEXT, 256):
            record("Logits", 28, model.lm_head(hidden[:, first:first + 256]), first)
        for value, rows in stats.items():
            largest.setdefault(value, {})[name] = rows
        stats.clear()
        print("done:", name, flush=True)
    out = DATA / "results" / args.model.stem / "ranges.json"
    out.write_text(json.dumps(largest) + "\n")
    print(f"\n{'value':<34}{'largest':>11}{'in layer':>9}{'at token':>9}{'smallest peak':>15}{'median peak':>13}"
          f"  largest in text")
    for value, by_text in largest.items():
        rows = [(text, *r) for text, rs in by_text.items() for r in rs]
        text, layer, top, _, _, position = max(rows, key=lambda r: r[2])
        medians = sorted(r[4] for r in rows)
        print(f"{value:<34}{top:>11.4g}{layer:>9}{position:>9}{min(r[3] for r in rows):>15.3g}"
              f"{medians[len(medians) // 2]:>13.3g}  {text}")


if __name__ == "__main__":
    main()
