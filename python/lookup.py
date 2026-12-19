"""How many tokens per pass would guessing by lookup give? Replays saved thinking answers.

Guess: copy the k tokens that followed the last occurrence of the latest n tokens. One pass over the
weights checks all the guesses and always yields one further token, so it gives accepted + 1 tokens.
Guesses are checked against sampled tokens, so the acceptance rate includes the effect of sampling.

    uv run python lookup.py --results w4a8
"""
import argparse
import json

from transformers import AutoTokenizer

from common import DATA, ORIGINAL, problems


def replay(tokens, start, n, k):
    """Passes needed to produce tokens[start:], and positions computed in them."""
    latest = {}  # n tokens -> index of the token that followed them

    def remember(first, last):
        for end in range(max(first, n), last):
            latest[tuple(tokens[end - n:end])] = end

    remember(0, start)
    i, passes, positions = start, 0, 0
    while i < len(tokens):
        source = latest.get(tuple(tokens[i - n:i]))
        guesses = tokens[source:source + k] if source is not None else []
        accepted = 0
        while (accepted < len(guesses) and i + accepted < len(tokens)
               and guesses[accepted] == tokens[i + accepted]):
            accepted += 1
        step = min(accepted + 1, len(tokens) - i)
        remember(i, i + step)
        i += step
        passes += 1
        positions += 1 + len(guesses)
    return passes, positions


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
parser.add_argument("--results", default="w4a8", help="folder in data/results")
args = parser.parse_args()

tokenizer = AutoTokenizer.from_pretrained(ORIGINAL)
questions = {p["id"]: p["question"] for p in problems(10_000)}
rows = [json.loads(line) for line in open(DATA / "results" / args.results / "thinking.jsonl")]
rows = [(tokenizer(questions[r["id"]]).input_ids, tokenizer(r["text"]).input_ids)
        for r in rows if r["finished"]]  # unfinished answers repeat themselves and would flatter it
print(f"{args.results}: {len(rows)} finished answers")
for n in (2, 3, 4):
    for k in (3, 7, 15):
        runs = [replay(q + a, len(q), n, k) for q, a in rows]
        passes = sum(p for p, _ in runs)
        print(f"match {n}, guess {k:>2}: {sum(len(a) for _, a in rows) / passes:.2f} tokens per pass, "
              f"{sum(p for _, p in runs) / passes:.1f} positions per pass")
