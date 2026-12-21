"""Check that the chip writing on its own gives the same tokens as the software choosing after each pass, for
`make check-writing`; --board uses the real board.

Both use the same random choices, so they must agree exactly. A third run adds a stop token from the middle of the
answer. In simulation, with few layers the text is nonsense, but the choices still have to agree.
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from board import board_with_model
from chip import INTERFACE, Chip, ChipError, SimulatedRegisters
from conversation import Conversation
from sampler import Sampler
from text import Text


def answer(args, prompt, stops, on_chip):
    registers = board_with_model() if args.board else SimulatedRegisters()
    try:
        chip, began = Chip(registers, args.layers), time.monotonic()
        talk = Conversation(chip, Sampler(args.temperature, args.top_p, args.seed), stops, guessing=False, on_chip=on_chip)
        tokens = list(talk.answer(prompt, args.new))
        print(f"{'the chip on its own' if on_chip else 'the software'}: {len(tokens)} tokens in "
              f"{time.monotonic() - began:.0f} s, {chip.total_cycles} cycles: {tokens}", flush=True)
        return tokens
    finally:
        registers.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--prompt", default="The capital of France is")
    parser.add_argument("--new", type=int, default=12, help="tokens to write")
    parser.add_argument("--layers", type=int, help="default: 2 in simulation, all on the board")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--board", action="store_true", help="use the real board instead of the simulation")
    args = parser.parse_args()
    args.layers = args.layers or (INTERFACE["layers"] if args.board else 2)

    text = Text()
    prompt = text.tokens(args.prompt)
    try:
        with ThreadPoolExecutor(1 if args.board else 2) as pool:  # there is only one board
            software, chip = pool.map(lambda on_chip: answer(args, prompt, text.stop_tokens, on_chip), (False, True))
        stop = software[len(software) // 2] if software else None
        stopped = answer(args, prompt, text.stop_tokens | {stop}, True) if software else []
    except (ChipError, OSError) as error:
        sys.exit(f"error: {error}")
    same = software == chip
    stopped_right = bool(software) and stopped == software[:software.index(stop)]
    print(f"RESULT {len(software)} tokens, {'the same' if same else 'different'}; with the stop token {stop}: "
          f"{len(stopped)} tokens, {'as expected' if stopped_right else 'wrong'}")
    sys.exit(0 if same and stopped_right and len(software) > 1 else 1)


if __name__ == "__main__":
    main()
