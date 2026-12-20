import mmap
import os
from functools import partial

import pytest

from board import PAGE, PART, BoardMemory, BoardRegisters, load_image, require_free_memory
from chip import BITS, REGISTERS, ChipError

# As on a KR260 whose upper memory is, or is not, left alone by Linux.
RESERVED = """00000000-7fefffff : System RAM
  00210000-0193ffff : Kernel code
a0000000-a0000fff : model
"""
USED = RESERVED + "800000000-87fffffff : System RAM\n"


@pytest.fixture
def memory(tmp_path):
    path = tmp_path / "memory"
    path.write_bytes(bytes(2 * mmap.PAGESIZE))
    return path


def test_registers_are_words_of_the_memory(memory):
    registers = BoardRegisters(memory, mmap.PAGESIZE)
    registers.put(0x14, 0x12345678)
    registers.put(REGISTERS["status"], 1 << BITS["finished"])
    registers.wait()
    assert registers.get(0x14) == 0x12345678
    registers.close()
    assert memory.read_bytes()[mmap.PAGESIZE + 0x14:][:4] == bytes.fromhex("78563412")


def test_the_memory_must_be_left_alone_by_linux(tmp_path):
    path = tmp_path / "iomem"
    path.write_text(RESERVED)
    require_free_memory(2**31, path=path)
    path.write_text(USED)
    with pytest.raises(ChipError, match="Linux uses"):
        require_free_memory(2**31, path=path)
    path.write_text("00000000-00000000 : System RAM\n")  # what users other than root see
    with pytest.raises(ChipError, match="root"):
        require_free_memory(2**31, path=path)


@pytest.fixture
def model(tmp_path):
    """A model file of more than one part, with another page in front of it in the memory."""
    path = tmp_path / "model.bin"
    path.write_bytes(os.urandom(PART + 3 * PAGE))
    content = tmp_path / "memory"
    content.write_bytes(bytes(PAGE + PART + 3 * PAGE))
    return path, content, partial(BoardMemory, path=content, address=PAGE)


def test_the_model_is_loaded_once(model):
    path, content, memory = model
    shown = []
    load_image(path, lambda *now: shown.append(now), open_memory=memory)
    assert content.read_bytes() == bytes(PAGE) + path.read_bytes()
    assert shown == [(PART, PART + 3 * PAGE), (PART + 3 * PAGE, PART + 3 * PAGE)]
    load_image(path, lambda *now: pytest.fail("loaded again"), open_memory=memory)
    load_image(path, lambda *now: shown.append(now), reload=True, open_memory=memory)
    assert len(shown) == 4


def test_a_damaged_model_is_loaded_again(model):
    path, content, memory = model
    load_image(path, open_memory=memory)
    with open(content, "r+b") as file:
        file.seek(-1, os.SEEK_END)
        file.write(bytes([path.read_bytes()[-1] ^ 1]))
    load_image(path, open_memory=memory)
    assert content.read_bytes()[PAGE:] == path.read_bytes()


def test_an_incomplete_model_is_refused(model):
    path, _, memory = model
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ChipError, match="not a complete model"):
        load_image(path, open_memory=memory)
