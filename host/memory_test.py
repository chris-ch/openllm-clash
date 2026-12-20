"""Check the memory through the four ports of the chip and measure its speed, with the design "memory_test".

    uv run python memory_test.py                      on simulated hardware, a small part of the memory
    ... memory_test.py --board                        on the real board: overwrites all memory of the chip (2 GB)
    ... memory_test.py --image                        check that the chip sees the complete model in its memory
"""
import argparse
import random
import sys
import time
from dataclasses import dataclass

from board import BoardRegisters, board_with_model, require_free_memory
from chip import BITS, IMAGE, IMAGE_ADDRESS, INTERFACE, ChipError, SimulatedRegisters
from model_image import known_description

TEST = INTERFACE["memory_test"]
REGISTERS, OPERATIONS = TEST["registers"], TEST["operations"]
BEAT = 64            # bytes
MOST = 2**22 - 1     # beats in one job
CLOCK = 250e6
PEAK = 19.2e9        # bytes per second of the KR260's memory
PASS_BEATS = 14_281_088     # all weights, see doc/qwen3-sizes.md
PASS_CYCLES = 14.87e6       # with one token and an almost empty context, when a beat comes every cycle


@dataclass(frozen=True)
class Result:
    cycles: int
    delay: int
    beats: int
    wrong: int
    sum: int
    waiting: tuple


class MemoryTest:
    def __init__(self, registers):
        self.registers = registers
        found = self.get("identification"), self.get("version")
        if found != (TEST["identification"], TEST["version"]):
            raise ChipError(f"not the memory test: identification {found[0]:#x}, version {found[1]}")
        self.put("image", IMAGE_ADDRESS // 4096)

    def put(self, name, value):
        self.registers.put(REGISTERS[name], value)

    def get(self, name):
        return self.registers.get(REGISTERS[name])

    def run(self, operation, first, count, seed=0):
        for name, value in dict(operation=OPERATIONS[operation], first=first, count=count, seed=seed,
                                control=1 << BITS["start"]).items():
            self.put(name, value)
        self.registers.wait()
        status = self.get("status")
        self.put("status", 1 << BITS["finished"])
        if status != 1 << BITS["finished"]:
            raise ChipError(f"the memory reported an error: status {status:#x}")
        return Result(*(self.get(name) for name in ("cycles", "delay", "beats", "wrong", "sum")),
                      waiting=tuple(self.get(f"waiting{port}") for port in range(4)))


def jobs(size):
    """First beat and number of beats of each job that together cover this many bytes."""
    return [(first, min(MOST, size // BEAT - first)) for first in range(0, size // BEAT, MOST)]


def wrong_beats(test, size, seed):
    """Fill everything before reading it back, so that an address that reaches the wrong place is noticed."""
    for first, count in jobs(size):
        test.run("fill", first, count, seed)
    return sum(test.run("read_range", first, count, seed).wrong for first, count in jobs(size))


def image_is_right(test, expected):
    """Whether the chip reads the same sum from its memory as the file has."""
    results = [test.run("read_range", first, count) for first, count in jobs(expected["size"])]
    return sum(result.sum for result in results) % 2**32 == expected["sum"]


def measured_clock(test, count=MOST):
    """Cycles per second, by the clock of the processor. Right to about 2%."""
    began = time.monotonic()
    cycles = test.run("read_range", 0, count).cycles
    return cycles / (time.monotonic() - began)


def speed(name, result):
    rate = result.beats / result.cycles
    print(f"{name:34} {rate:6.1%} of the cycles deliver, {rate * BEAT * CLOCK / 1e9:5.2f} GB/s, {rate * BEAT * CLOCK / PEAK:4.0%} of the "
          f"peak; first data after {result.delay} cycles; ports waited {', '.join(f'{w / result.cycles:.1%}' for w in result.waiting)}")
    return rate


def pass_cycles(rate):
    """Of the model, if its weights arrive at this rate."""
    return PASS_CYCLES + PASS_BEATS * (1 / rate - 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--board", action="store_true", help="use the real board instead of the simulation")
    parser.add_argument("--megabytes", type=int, help="how much to check (default: 2, or 2048 on the board)")
    parser.add_argument("--random", action="store_true", help="simulate a memory that pauses and answers late")
    parser.add_argument("--image", action="store_true", help="check the model in the memory instead; loads it if necessary")
    args = parser.parse_args()
    size = (args.megabytes or (2048 if args.board else 2)) * 2**20
    limit = 2**31 if args.board else INTERFACE["layout"]["end"]
    if not 0 < size <= limit:
        parser.error(f"--megabytes must be from 1 to {limit // 2**20}")
    registers = None
    try:
        if args.board and args.image:
            registers = board_with_model()
        elif args.board:
            require_free_memory(2**31)
            registers = BoardRegisters()
        else:
            registers = SimulatedRegisters(args.random, "memory_test", IMAGE if args.image else None)
        test, wrong = MemoryTest(registers), 0
        if args.image:
            right = image_is_right(test, known_description())
            print("RESULT the chip sees the complete model" if right else "RESULT the model in memory is damaged")
            sys.exit(0 if right else 1)
        if args.board:
            clock = measured_clock(test)
            print(f"the clock of the chip runs at about {clock / 1e6:.0f} MHz")
            if abs(clock / CLOCK - 1) > 0.05:
                raise ChipError(f"the clock should run at {CLOCK / 1e6:.0f} MHz")
        for seed in (random.getrandbits(32), 0, 0xFFFFFFFF):
            found = wrong_beats(test, size, seed)
            wrong += found
            print(f"{size // 2**20} MB filled and read back with seed {seed:#010x}: {found} of {size // BEAT} beats wrong", flush=True)
        rate = speed("weights, one long read:", test.run("read_range", 0, min(size // BEAT, MOST)))
        for position in (99, 999, INTERFACE["context"] - 1):
            speed(f"K and V of {position + 1} positions:", test.run("read_cache", 0, position))
        cycles = pass_cycles(rate)
        print(f"RESULT {wrong} wrong beats; at this speed the model needs {cycles / CLOCK * 1000:.1f} ms for a token with a short "
              f"context, {CLOCK / cycles:.1f} tokens/s without guessing")
    except (ChipError, OSError) as error:
        sys.exit(f"error: {error}")
    finally:
        if registers:
            registers.close()
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
