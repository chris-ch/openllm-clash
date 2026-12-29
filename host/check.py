"""Compare the candidates of the chip with those of the Python model, for `make check-model`; --board uses the real board,
and --netlist the first layer of the chip as Vivado built it, for `make check-netlist`.

Runs twice, in simulation at the same time: with a steady memory and four positions in each pass, and with a memory that pauses and
answers late at random and passes of all sizes. The netlist is slow and gets only the first of these. The expected candidates come from python/expected_tokens.py.
"""
import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from board import board_with_model
from chip import ROOT, Candidate, Chip, ChipError, SimulatedRegisters

# Number of positions, and whether the candidates are wanted. Repeated until the end.
STEADY, MIXED = ((4, True),), ((1, False), (3, True), (2, True), (1, True))

EXPECTED = ROOT / "temp" / "model" / "expected.json"
EXPECTED_NETLIST = ROOT / "temp" / "model" / "expected-1.json"  # one layer


def wrong_candidates(expected, random, board=False, design="accelerator"):
    """Number of candidates checked, and how many are wrong."""
    name = ("mixed passes" if random else "passes of four") if board else ("random pauses" if random else "steady memory")
    checked = wrong = 0
    registers = board_with_model() if board else SimulatedRegisters(random, design)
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
            print(f"{name}: {len(now)} tokens from position {position}: {chip.cycles} cycles, took "
                  f"{time.monotonic() - began:.3g} s" + (f", {different} of {count} candidates wrong" if wanted else ""), flush=True)
            position += len(now)
    finally:
        registers.close()
    return checked, wrong


def main():
    board, netlist = "--board" in sys.argv[1:], "--netlist" in sys.argv[1:]
    expected = json.loads((EXPECTED_NETLIST if netlist else EXPECTED).read_text())
    design = "netlist" if netlist else "accelerator"
    runs = (False,) if netlist else (False, True)
    try:
        with ThreadPoolExecutor(1 if board else 2) as pool:  # there is only one board
            results = list(pool.map(lambda random: wrong_candidates(expected, random, board, design), runs))
    except (ChipError, OSError) as error:
        sys.exit(f"error: {error}")
    checked, wrong = (sum(column) for column in zip(*results))
    print(f"RESULT {checked} candidates checked, {wrong} wrong")
    sys.exit(0 if checked and not wrong else 1)


if __name__ == "__main__":
    main()
