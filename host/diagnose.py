"""Find out why the chip computes wrong results on a board whose memory test passes. Run by `./openllm diagnose`.

    ... diagnose.py --board memory     with the memory test loaded: do the processor and the chip see the same bytes?
    ... diagnose.py --board model      with the model loaded: one layer and all layers, each pass twice

Neither overwrites the model. The memory part uses the start of the KV cache and the end of the chip's memory.
"""
import argparse
import ctypes
import json
import sys

from board import PAGE, BoardMemory, BoardRegisters, board_with_model, require_free_memory
from chip import ROOT, Candidate, Chip, ChipError, INTERFACE
from memory_test import BEAT, MemoryTest

SIZE = 2**31
PLACES = {"start of the KV cache": INTERFACE["layout"]["keys"] // BEAT, "end of the memory": SIZE // BEAT - 4096}
BEATS = 4096  # 256 KiB at each place
SEEDS = 0x1234_5678, 0x9ABC_DEF0
EXPECTED = {1: ROOT / "temp" / "model" / "expected-1.json", 28: ROOT / "temp" / "model" / "expected.json"}


def word(seed, beat, i):
    """Word i of a beat after the chip's fill, as in OpenLLM.Board.MemoryTest.patternAt."""
    rotated = (seed << i | seed >> (32 - i)) & 0xFFFF_FFFF if i else seed
    return rotated ^ ((beat << 6 | i) & 0xFFFF_FFFF)


def origin(seed, found):
    """Which beat and word of the pattern a word that was read belongs to, if any."""
    for i in range(16):
        rest = found ^ word(seed, 0, i)
        if rest & 63 == 0:
            return rest >> 6, i
    return None


def words(memory, at):
    """The 16 words of a beat, read as the processor sees them, 8 bytes at a time."""
    longs = (ctypes.c_uint64 * (BEAT // 8)).from_buffer(memory.map, at)
    return [half for long in longs for half in (long & 0xFFFF_FFFF, long >> 32)]


def memory_part():
    require_free_memory(SIZE)
    registers, memory = BoardRegisters(), BoardMemory(SIZE)
    faults = 0
    try:
        test = MemoryTest(registers)
        for name, first in PLACES.items():
            # The chip writes, the processor reads.
            test.run("fill", first, BEATS, SEEDS[0])
            shown = wrong = 0
            for beat in range(first, first + BEATS):
                found = words(memory, beat * BEAT)
                for i, value in enumerate(found):
                    if value != word(SEEDS[0], beat, i):
                        wrong += 1
                        if shown < 8:
                            shown += 1
                            print(f"  beat {beat}, word {i}: found {value:#010x}, which is the chip's word "
                                  f"{origin(SEEDS[0], value)} (beat, word)")
            print(f"{name}: written by the chip, read by the processor: {wrong} of {BEATS * 16} words wrong")
            # The processor writes, the chip reads.
            for beat in range(first, first + BEATS):
                longs = (ctypes.c_uint64 * (BEAT // 8)).from_buffer(memory.map, beat * BEAT)
                for k in range(BEAT // 8):
                    longs[k] = word(SEEDS[1], beat, 2 * k) | word(SEEDS[1], beat, 2 * k + 1) << 32
            seen = test.run("read_range", first, BEATS, SEEDS[1]).wrong
            print(f"{name}: written by the processor, read by the chip: {seen} of {BEATS} beats wrong")
            faults += wrong + seen
    finally:
        del memory
        registers.close()
    print(f"RESULT memory: {'the processor and the chip see the same bytes' if not faults else f'{faults} differences'}")
    return faults == 0


def model_part():
    registers = board_with_model()
    try:
        for layers, path in EXPECTED.items():
            steps = json.loads(path.read_text())["steps"]
            chip = Chip(registers, layers)
            for position in (0, 4):
                tokens = [token for token, _ in steps[position:position + 4]]
                best = [[Candidate(*pair) for pair in pairs] for _, pairs in steps[position:position + 4]]
                for run in (1, 2):
                    found = chip.candidates(tokens, position)
                    wrong = sum(a != b for f, b in zip(found, best) for a, b in zip(f, b))
                    print(f"{layers} layers, position {position}, run {run}: {chip.cycles} cycles, {wrong} of 80 candidates wrong")
                    if run == 1 and position == 0:
                        print(f"  expected for the first token: {[(c.token, c.logit) for c in best[0][:5]]}")
                        print(f"  found:                        {[(c.token, c.logit) for c in found[0][:5]]}")
    finally:
        registers.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--board", action="store_true", required=True, help="this only runs on the real board")
    parser.add_argument("part", choices=("memory", "model"))
    args = parser.parse_args()
    try:
        if args.part == "memory":
            memory_part()
        else:
            model_part()
    except (ChipError, OSError) as error:
        sys.exit(f"error: {error}")


if __name__ == "__main__":
    main()
