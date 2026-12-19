"""Compare thinking scores on the problems that every model has answered.

    uv run python compare.py qwen3-1.7b gptq-32 w4a8

The first model is the reference. "chance" is the probability of a split at least this uneven
between lost and gained problems if both models were equally good (two-sided sign test).
"""
import json
import math
import sys

from common import DATA


def answers(name):
    path = DATA / "results" / name / "thinking.jsonl"
    return {r["id"]: r for r in map(json.loads, open(path))} if path.exists() else {}


def chance(lost, gained):
    n, k = lost + gained, min(lost, gained)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


names = sys.argv[1:]
models = [answers(name) for name in names]
shared = set.intersection(*(set(m) for m in models))
for group in ("gsm8k", "math500"):
    ids = [i for i in shared if i.startswith(group + "-")]
    if not ids:
        continue
    print(f"\n{group}, {len(ids)} problems answered by all models")
    print(f"{'model':<12} {'correct':>8} {'unfinished':>11} {'mean tokens':>12} {'lost':>5} {'gained':>7} {'chance':>7}")
    for name, rows in zip(names, models):
        lost = sum(models[0][i]["correct"] and not rows[i]["correct"] for i in ids)
        gained = sum(rows[i]["correct"] and not models[0][i]["correct"] for i in ids)
        print(f"{name:<12} {sum(rows[i]['correct'] for i in ids):>8} "
              f"{sum(not rows[i]['finished'] for i in ids):>11} "
              f"{sum(rows[i]['tokens'] for i in ids) / len(ids):>12.0f} "
              + (f"{lost:>5} {gained:>7} {chance(lost, gained):>7.2f}" if rows is not models[0] else ""))
