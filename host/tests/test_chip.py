import pytest

from chip import BITS, INTERFACE, REGISTERS, Candidate, Chip, ChipError


class FakeRegisters:
    """Registers of hardware that answers with the given (token, logit) pairs, one list for each position."""

    def __init__(self, pairs=(), status=1 << BITS["finished"], identification=INTERFACE["identification"]):
        self.lists, self.final_status = pairs, status
        self.values = {REGISTERS["identification"]: identification, REGISTERS["version"]: INTERFACE["version"]}
        self.started = []

    def put(self, address, value):
        self.values[address] = value
        if address == REGISTERS["control"]:
            self.started.append(tuple(self.values[REGISTERS[name]] for name in ("position", "options", "image"))
                                + tuple(self.values.get(REGISTERS["tokens"] + 4 * i) for i in range(4)))

    def wait(self):
        self.values[REGISTERS["status"]] = self.final_status
        self.values[REGISTERS["cycles"]] = 1000
        for place, pairs in enumerate(self.lists):
            for i in range(INTERFACE["candidates"]):
                token, logit = pairs[i] if i < len(pairs) else (0, 0)
                address = REGISTERS["candidates"] + place * INTERFACE["candidate_stride"] + 8 * i
                self.values[address] = (i < len(pairs)) << BITS["valid"] | token
                self.values[address + 4] = logit & 0xFFFFFFFF

    def get(self, address):
        return self.values[address]


def test_tokens_are_started_and_their_candidates_are_read():
    registers = FakeRegisters([[(151935, 4000), (7, -3)], [(8, 5)]])
    chip = Chip(registers)
    assert chip.candidates([9625, 12], 3) == [[Candidate(151935, 4000), Candidate(7, -3)], [Candidate(8, 5)]]
    assert chip.candidates([1], 5, wanted=False) == [[]]
    assert chip.candidates([1, 2, 3, 4], 6, wanted=False) == [[]] * 4
    assert registers.started == [(3, 0x11C01, 0x800000, 9625, 12, None, None), (5, 0x1C00, 0x800000, 1, 12, None, None),
                                 (6, 0x31C00, 0x800000, 1, 2, 3, 4)]
    assert chip.cycles == 1000


def test_errors_are_reported():
    with pytest.raises(ChipError, match="not the expected hardware"):
        Chip(FakeRegisters(identification=0))
    with pytest.raises(ChipError, match="read_error"):
        Chip(FakeRegisters(status=0b110)).candidates([1], 0)
    last = INTERFACE["context"] - 1
    for tokens, position in (([INTERFACE["vocabulary"]], 0), ([0, -1], 0), ([0], last + 1), ([0, 0], last), ([], 0), ([0] * 5, 0)):
        with pytest.raises(ValueError):
            Chip(FakeRegisters()).candidates(tokens, position)
