"""The registers and the memory of the real board. Needs root."""
import ctypes
import mmap
import os
import re
import sys
import time

from chip import BITS, IMAGE, IMAGE_ADDRESS, REGISTERS, ChipError

REGISTER_ADDRESS = 0xA000_0000  # see tools/board.tcl
PATIENCE = 60  # seconds
PAGE = 4096
PART = 2**22  # bytes to load at once
SAMPLES = 64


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
        while not self.get(REGISTERS["status"]) & (1 << BITS["finished"] | 1 << BITS["news"]):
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


class BoardMemory:
    """The memory of the chip. The processor has no cache for it and allows only aligned accesses, so data moves in whole
    pages, or word by word."""

    def __init__(self, size, path="/dev/mem", address=IMAGE_ADDRESS):
        file = os.open(path, os.O_RDWR | os.O_SYNC)
        try:
            self.map = mmap.mmap(file, size, offset=address)
        finally:
            os.close(file)

    def load(self, file, at, size):
        """Read this part of an open file straight into the same place of the memory."""
        with memoryview(self.map) as view, view[at:at + size] as part:
            if os.preadv(file, [part], at) != size:
                raise ChipError("cannot read the model file")

    def page(self, at):
        words = (ctypes.c_uint64 * (PAGE // 8)).from_buffer(self.map, at)
        return bytes((ctypes.c_uint64 * (PAGE // 8))(*words))

    def close(self):
        self.map.close()


def is_loaded(memory, file, size):
    """Compares pages from everywhere in the model. The memory keeps its content until the board is switched off."""
    pages = size // PAGE
    places = {i * (pages - 1) // (SAMPLES - 1) * PAGE for i in range(SAMPLES)}
    return all(memory.page(at) == os.pread(file, PAGE, at) for at in sorted(places))


def load_image(path=IMAGE, progress=lambda done, size: None, reload=False, open_memory=BoardMemory):
    """Put the model into the memory, unless it is there already."""
    size = os.path.getsize(path)
    if size == 0 or size % PAGE:
        raise ChipError(f"{path} is not a complete model")
    memory, file = open_memory(size), os.open(path, os.O_RDONLY)
    try:
        if not reload and is_loaded(memory, file, size):
            return
        for at in range(0, size, PART):
            part = min(PART, size - at)
            memory.load(file, at, part)
            progress(at + part, size)
        if not is_loaded(memory, file, size):
            raise ChipError("the memory does not keep the model")
    finally:
        os.close(file)
        memory.close()


def show_loading(done, size):
    print(f"\rloading the model: {done / size:.0%}", end="\n" if done == size else "", file=sys.stderr, flush=True)


def board_with_model(reload=False):
    """The registers of the real board, with the model in its memory."""
    require_free_memory(2**31)
    load_image(progress=show_loading, reload=reload)
    return BoardRegisters()
