"""The registers of the real board, and a check that its memory may be used. Needs root."""
import ctypes
import mmap
import os
import re
import time

from chip import BITS, IMAGE_ADDRESS, REGISTERS, ChipError

REGISTER_ADDRESS = 0xA000_0000  # see tools/board.tcl
PATIENCE = 60  # seconds


class BoardRegisters:
    """Both designs have their status register at the same place."""

    def __init__(self, path="/dev/mem", address=REGISTER_ADDRESS):
        file = os.open(path, os.O_RDWR | os.O_SYNC)
        try:
            self.page = mmap.mmap(file, mmap.PAGESIZE, offset=address)
        finally:
            os.close(file)
        # Exactly one access of 32 bits each time, which slices of the mmap would not guarantee.
        self.words = (ctypes.c_uint32 * (mmap.PAGESIZE // 4)).from_buffer(self.page)

    def put(self, address, value):
        self.words[address // 4] = value

    def get(self, address):
        return self.words[address // 4]

    def wait(self):
        end = time.monotonic() + PATIENCE
        while not self.get(REGISTERS["status"]) >> BITS["finished"] & 1:
            if time.monotonic() > end:
                raise ChipError("the hardware does not finish")
            time.sleep(0.0002)

    def close(self):
        del self.words
        self.page.close()


def require_free_memory(size, start=IMAGE_ADDRESS, path="/proc/iomem"):
    """Stops if Linux uses any of the memory that the chip is going to overwrite."""
    with open(path) as file:
        found = re.findall(r"^\s*([0-9a-f]+)-([0-9a-f]+) : System RAM$", file.read(), re.MULTILINE)
    regions = [(int(a, 16), int(b, 16)) for a, b in found]
    if not any(last for _, last in regions):
        raise ChipError("cannot see which memory Linux uses; run as root")
    for first, last in regions:
        if first < start + size and last >= start:
            raise ChipError(f"Linux uses the memory from {first:#x} to {last:#x}; reserve it for the chip first")
