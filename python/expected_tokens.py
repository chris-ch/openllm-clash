"""Write what the hardware must answer to a short prompt, for `make check-model`.

    uv run python expected_tokens.py --prompt "The capital of France is" --new 3

For each position: the token, and the 20 best candidates with their logits, or none for the prompt before its last
token. New tokens are always the best candidate.
"""
import argparse
import json

import torch
from transformers import AutoTokenizer

from common import DATA, ORIGINAL
from integer import LAYERS, Integer
import integer

OUT = DATA.parent / "temp" / "model" / "expected.json"


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--chat", action="store_true", help="use the chat template, with thinking")
    parser.add_argument("--new", type=int, default=3)
    parser.add_argument("--layers", type=int, default=LAYERS, help="use only the first layers, for a quick test")
    args = parser.parse_args()
    integer.LAYERS = args.layers
    tokenizer = AutoTokenizer.from_pretrained(ORIGINAL)
    model = Integer(device="cpu")
    text = args.prompt
    if args.chat:
        text = tokenizer.apply_chat_template([dict(role="user", content=text)], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=True)
    tokens, cache, steps = tokenizer(text).input_ids, {}, []
    prompt = len(tokens)
    for position in range(prompt + args.new - 1):
        logits = model.logits(model.hidden(torch.tensor([tokens[position]]), cache))[0].tolist()
        best = sorted(range(len(logits)), key=lambda t: (-logits[t], t))[:20]
        wanted = position >= prompt - 1
        steps.append((tokens[position], [(t, logits[t]) for t in best if wanted]))
        if wanted:
            tokens.append(best[0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(dict(layers=args.layers, steps=steps)))
    print(prompt, "tokens:", repr(tokenizer.decode(tokens[:prompt])), "->", repr(tokenizer.decode(tokens[prompt:])))


if __name__ == "__main__":
    main()
