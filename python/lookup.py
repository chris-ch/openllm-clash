"""How fast would the chip write with guessing? Replays saved thinking answers with the guesser of the host software.

One pass over the weights checks all the guesses and always yields one further token. Guesses are checked against the
saved, sampled tokens, so the results include the effect of sampling. The time of a pass is calculated from the cycles
measured in simulated hardware (doc/qwen3-results.md, "Four positions per pass").

    uv run python lookup.py --results w4a8
"""
import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from common import DATA, ORIGINAL, problems

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "host"))
from guesser import Guesser  # noqa: E402

CLOCK = 250e6


def cycles(positions, context):
    """K and V take 4 beats for each head and position, and are read again for the third and fourth position."""
    cache = 4 * 8 * 28 * context * 1.03
    return 14.87e6 + 0.503e6 * (positions - 1) + cache * ((positions + 1) // 2)


def replay(question, answer, most):
    """Passes, positions and cycles needed to write the answer."""
    guesser, i, passes, positions, total = Guesser(question), 0, 0, 0, 0
    while i < len(answer):
        guesses = guesser.guesses(most)
        passes, positions = passes + 1, positions + 1 + len(guesses)
        total += cycles(1 + len(guesses), len(question) + i)
        for guess in guesses + [None]:
            if i == len(answer):
                break
            token = answer[i]
            guesser.add(token)
            i += 1
            if token != guess:
                break
    return passes, positions, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--results", default="w4a8", help="folder in data/results")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(ORIGINAL)
    questions = {p["id"]: p["question"] for p in problems(10_000)}
    rows = [json.loads(line) for line in open(DATA / "results" / args.results / "thinking.jsonl")]
    rows = [(tokenizer(questions[r["id"]]).input_ids, tokenizer(r["text"]).input_ids)
            for r in rows if r["finished"]]  # unfinished answers repeat themselves and would flatter it
    count = sum(len(a) for _, a in rows)
    print(f"{args.results}: {len(rows)} finished answers, {count} tokens")
    for most in range(4):
        runs = [replay(q, a, most) for q, a in rows]
        passes, positions, total = (sum(column) for column in zip(*runs))
        speeds = sorted(len(a) * CLOCK / t for (_, a), (_, _, t) in zip(rows, runs))
        print(f"up to {most} guesses: {count / passes:.2f} tokens and {positions / passes:.2f} positions per pass, "
              f"{count * CLOCK / total:.1f} tokens/s; single answers {speeds[0]:.1f} to {speeds[-1]:.1f}")


if __name__ == "__main__":
    main()
