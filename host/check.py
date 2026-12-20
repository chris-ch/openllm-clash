"""Compare the candidates of the chip with those of the Python model, for `make check-model`.

Runs twice at the same time: with a steady memory, and with one that pauses and answers late at random. The expected
candidates come from python/expected_tokens.py.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from chip import ROOT, Candidate, Chip, SimulatedRegisters

EXPECTED = ROOT / "temp" / "model" / "expected.json"


def wrong_candidates(expected, random):
    """Number of candidates checked, and how many are wrong."""
    name, checked, wrong = "random pauses" if random else "steady memory", 0, 0
    registers = SimulatedRegisters(random)
    try:
        chip = Chip(registers, expected["layers"])
        for position, (token, best) in enumerate(expected["steps"]):
            began = time.monotonic()
            found = chip.candidates(token, position, wanted=bool(best))
            best = [Candidate(*pair) for pair in best]
            different = sum(a != b for a, b in zip(found, best)) + abs(len(found) - len(best))
            checked, wrong = checked + len(best), wrong + different
            print(f"{name}: position {position}, token {token}: {chip.cycles} cycles, simulated in "
                  f"{time.monotonic() - began:.0f} s" + (f", {different} of {len(best)} candidates wrong" if best else ""), flush=True)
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
