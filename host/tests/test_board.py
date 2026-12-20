import mmap

import pytest

from board import BoardRegisters, require_free_memory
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
