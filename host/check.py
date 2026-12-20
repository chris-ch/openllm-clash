"""Compare the candidates of the chip with those of the Python model, for `make check-model`.

Runs twice at the same time: with a steady memory and four positions in each pass, and with a memory that pauses and
answers late at random and passes of all sizes. The expected candidates come from python/expected_tokens.py.
"""
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from chip import ROOT, Candidate, Chip, SimulatedRegisters

# Number of positions, and whether the candidates are wanted. Repeated until the end.
STEADY, MIXED = ((4, True),), ((1, False), (3, True), (2, True), (1, True))

EXPECTED = ROOT / "temp" / "model" / "expected.json"


def wrong_candidates(expected, random):
    """Number of candidates checked, and how many are wrong."""
    name, checked, wrong = "random pauses" if random else "steady memory", 0, 0
    registers = SimulatedRegisters(random)
    try:
        chip = Chip(registers, expected["layers"])
        position, steps = 0, expected["steps"]
        for size, wanted in itertools.cycle(MIXED if random else STEADY):
            now = steps[position:position + size]
            if not now:
                break
            began = time.monotonic()
            found = chip.candidates([token for token, _ in now], position, wanted)
            best = [[Candidate(*pair) for pair in pairs] if wanted else [] for _, pairs in now]
            different = sum(a != b for pair in zip(found, best, strict=True) for a, b in itertools.zip_longest(*pair))
            count = sum(map(len, best))
            checked, wrong = checked + count, wrong + different
            print(f"{name}: {len(now)} tokens from position {position}: {chip.cycles} cycles, simulated in "
                  f"{time.monotonic() - began:.0f} s" + (f", {different} of {count} candidates wrong" if wanted else ""), flush=True)
            position += len(now)
    finally:
        registers.close()
    return checked, wrong


def main():
    expected = json.loads(EXPECTED.read_text())
    with ThreadPoolExecutor() as pool:
        results = list(pool.map(lambda random: wrong_candidates(expected, random), (False, True)))
    checked, wrong = (sum(column) for column in zip(*results))
    print(f"RESULT {checked} candidates checked, {wrong} wrong")
    sys.exit(0 if checked and not wrong else 1)


if __name__ == "__main__":
    main()
