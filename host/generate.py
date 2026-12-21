"""Let the chip write text.

    uv run python generate.py "The capital of France is" --new 10     continue a text
    uv run python generate.py --chat "What is 2 + 2?"                 one question, with thinking
    uv run python generate.py --chat                                  a conversation; /new starts again, Ctrl-D quits
    uv run python generate.py --chat --on-chip                        the chip chooses and writes on its own

Without --board, the chip is simulated (tools/simulator.sh), at about 30 seconds per token.
"""
import argparse
import sys
import time

from board import board_with_model
from chip import INTERFACE, Chip, ChipError, SimulatedRegisters
from conversation import Conversation
from sampler import Sampler
from text import Text

CLOCK = 250e6  # of the real chip


def note(text, end="\n"):
    print(text, end=end, file=sys.stderr, flush=True)


def progress(done, total):
    note(f"\rreading the prompt: {done} of {total} tokens", end="\n" if done == total else "")


def written(conversation, text, prompt, limit, start=""):
    """Print the answer while it is generated, after the text it continues, and return it."""
    chip, began, stream, answer, count = conversation.chip, time.monotonic(), text.stream(), "", 0
    before = first = chip.total_cycles
    for token in conversation.answer(prompt, limit, progress):
        if count == 0:
            first = chip.total_cycles
        count += 1
        piece = stream(token)
        answer += piece
        print(start + piece, end="", flush=True)
        start = ""
    print(start, flush=True)
    if count and conversation.on_chip:
        note(f"[{count} tokens in {time.monotonic() - began:.0f} s here; the chip itself at 250 MHz, with the end of the "
             f"prompt: {(chip.total_cycles - before) / CLOCK:.2f} s]")
    elif count:
        note(f"[{count} tokens in {time.monotonic() - began:.0f} s here; the chip itself at 250 MHz: first token after "
             f"{(first - before) / CLOCK:.2f} s"
             + (f", then {(count - 1) * CLOCK / (chip.total_cycles - first):.1f} tokens/s]" if count > 1 else "]"))
    return answer


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--chat", action="store_true", help="use the chat format")
    parser.add_argument("--board", action="store_true", help="use the real board instead of the simulation")
    parser.add_argument("--reload", action="store_true", help="load the model into the board's memory even if it seems to be there")
    parser.add_argument("--no-think", action="store_true", help="chat without thinking")
    parser.add_argument("--new", type=int, help="most tokens to write; default: until the model stops")
    parser.add_argument("--temperature", type=float, help="0 always takes the best candidate (default: 0.6, or 0.7 without thinking)")
    parser.add_argument("--top-p", type=float, help="default: 0.95, or 0.8 without thinking")
    parser.add_argument("--seed", type=int, help="repeat the same random choices")
    parser.add_argument("--no-guess", action="store_true", help="one token per pass; slower, but the same text")
    parser.add_argument("--on-chip", action="store_true", help="let the chip choose and write on its own; the same text as --no-guess")
    parser.add_argument("--layers", type=int, default=INTERFACE["layers"], help="fewer are faster, but the text is nonsense")
    args = parser.parse_args()
    if not (args.prompt or args.chat):
        parser.error("give a prompt, or --chat for a conversation")
    if args.temperature is None:
        args.temperature = 0.7 if args.no_think else 0.6
    if args.top_p is None:
        args.top_p = 0.8 if args.no_think else 0.95

    text = Text()
    registers = None
    try:
        registers = board_with_model(args.reload) if args.board else SimulatedRegisters()
        chip = Chip(registers, args.layers)
        conversation = Conversation(chip, Sampler(args.temperature, args.top_p, args.seed), text.stop_tokens,
                                    guessing=not args.no_guess, on_chip=args.on_chip)
        if not args.chat:
            written(conversation, text, text.tokens(args.prompt), args.new, start=args.prompt)
            return
        messages, question = [], args.prompt
        while True:
            if question is None:
                question = input("\nyou> ").strip()
            if question == "/new":
                messages = []
            elif question:
                messages.append(dict(role="user", content=question))
                answer = written(conversation, text, text.chat(messages, not args.no_think), args.new)
                # Qwen3 expects earlier thinking to be left out of the history.
                messages.append(dict(role="assistant", content=answer.split("</think>")[-1].strip()))
            question = None
            if args.prompt:
                return
    except (EOFError, KeyboardInterrupt):
        print()
    except (ChipError, OSError, ValueError) as error:
        sys.exit(f"error: {error}")
    finally:
        if registers:
            registers.close()


if __name__ == "__main__":
    main()
