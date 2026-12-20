"""The file with the complete model as the chip reads it. Run this to print its size and sum, for the memory test."""
import array
import json
import sys

from chip import IMAGE

PART = 2**24  # bytes


def description(path=IMAGE):
    """Size, and the sum of all 32-bit words as the memory test computes it."""
    size = total = 0
    with open(path, "rb") as file:
        while part := file.read(PART):
            words = array.array("I", part)
            if sys.byteorder == "big":
                words.byteswap()
            total += sum(words)
            size += len(part)
    return dict(size=size, sum=total % 2**32)


def known_description(path=IMAGE):
    """From the file next to the model if there is one, because adding up takes minutes on the board."""
    beside = path.with_suffix(".json")
    return json.loads(beside.read_text()) if beside.exists() else description(path)


if __name__ == "__main__":
    print(json.dumps(description()))
