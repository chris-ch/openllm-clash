"""Where does the integer model lose precision? (plan step 1d)

    uv run python sweep_integer.py steps     one step in integers at a time, and cheaper variants
    uv run python sweep_integer.py long      full 8,192-token thinking text and code

The reference computes every step exactly, with the same 4-bit weights and INT8 formats. KL is the mean
divergence of the next-token probabilities from the reference; "same top" is how often both models put
the same token first.
"""
import sys

import torch
from transformers import AutoTokenizer

import integer
from common import ORIGINAL
from integer import STEPS, Integer
from ranges import texts


@torch.inference_mode()
def outputs(model, ids, every):
    """Log-probabilities at every `every`-th position."""
    cache = {}  # in parts, because 8,192 positions at once do not fit on the GPU
    parts = [model.hidden(part, cache) for part in ids.split(2048)]
    hidden = [torch.cat(p)[::every] for p in zip(*parts)]
    cache.clear()
    count = len(hidden[0])
    return torch.cat([(model.logits([p[i:i + 256] for p in hidden]).float() / 256).log_softmax(-1).half().cpu()
                      for i in range(0, count, 256)])


def compare(name, reference, found, following):
    kl = same = 0.0
    for a, b in zip(reference.split(256), found.split(256)):
        a, b = a.cuda().float(), b.cuda().float()
        kl += (a.exp() * (a - b)).sum().item()
        same += (a.argmax(-1) == b.argmax(-1)).sum().item()
    n = len(reference)
    pick = torch.arange(len(following))

    def perplexity(x):
        return x[pick, following].float().mean().neg().exp().item()
    print(f"{name:<34} KL {kl / n:.5f}   same top {100 * same / n:5.1f}%   perplexity "
          f"{perplexity(found):.3f} (reference {perplexity(reference):.3f})", flush=True)


def run(ids, exact, every, **settings):
    before = {k: getattr(integer, k) for k in settings}
    for k, v in settings.items():
        setattr(integer, k, v)
    model = Integer(exact=exact)
    found = outputs(model, ids, every)
    for k, v in before.items():
        setattr(integer, k, v)
    clipped = {k: int(v) for k, v in model.saturated.items() if v}
    if clipped:
        print("saturated:", clipped)
    return found


if __name__ == "__main__":
    what = sys.argv[1]
    contexts = dict(texts(AutoTokenizer.from_pretrained(ORIGINAL)))
    if what == "long":
        for name in ("thinking, MATH-500", "Haskell code"):
            ids = torch.tensor(contexts[name])
            following = ids[1::8]
            compare(name, run(ids, STEPS, 8), run(ids, (), 8), following)
    else:
        ids = torch.tensor(contexts["encyclopedia"][:1024] + contexts["thinking, MATH-500"][:1024])
        following = ids[1::2]
        reference = run(ids, STEPS, 2)
        compare("all steps in integers", reference, run(ids, (), 2), following)
        for step in STEPS:
            compare("only " + step, reference, run(ids, set(STEPS) - {step}, 2), following)
        for label, settings in (("exponentials in 16 bits", dict(EXP_FRACTION=15)),
                                ("exponentials in 12 bits", dict(EXP_FRACTION=11)),
                                ("K and V scale mantissa 8 bits", dict(KV_BITS=8)),
                                ("K and V scale mantissa 6 bits", dict(KV_BITS=6))):
            compare(label, reference, run(ids, (), 2, **settings), following)
