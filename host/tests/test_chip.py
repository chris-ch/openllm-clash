import pytest

from chip import BITS, INTERFACE, REGISTERS, Candidate, Chip, ChipError


class FakeRegisters:
    """Registers of hardware that answers with the given (token, logit) pairs."""

    def __init__(self, pairs=(), status=1 << BITS["finished"], identification=INTERFACE["identification"]):
        self.pairs, self.final_status = list(pairs), status
        self.values = {REGISTERS["identification"]: identification, REGISTERS["version"]: INTERFACE["version"]}
        self.started = []

    def put(self, address, value):
        self.values[address] = value
        if address == REGISTERS["control"]:
            self.started.append(tuple(self.values[REGISTERS[name]] for name in ("token", "position", "options", "image")))

    def wait(self):
        self.values[REGISTERS["status"]] = self.final_status
        self.values[REGISTERS["cycles"]] = 1000
        for i in range(INTERFACE["candidates"]):
            token, logit = self.pairs[i] if i < len(self.pairs) else (0, 0)
            self.values[REGISTERS["candidates"] + 8 * i] = (i < len(self.pairs)) << BITS["valid"] | token
            self.values[REGISTERS["candidates"] + 8 * i + 4] = logit & 0xFFFFFFFF

    def get(self, address):
        return self.values[address]


def test_a_token_is_started_and_its_candidates_are_read():
    registers = FakeRegisters([(151935, 4000), (7, -3)])
    chip = Chip(registers)
    assert chip.candidates(9625, 3) == [Candidate(151935, 4000), Candidate(7, -3)]
    assert chip.candidates(1, 4, wanted=False) == []
    assert registers.started == [(9625, 3, 0x1C01, 0x800000), (1, 4, 0x1C00, 0x800000)]
    assert chip.cycles == 1000


def test_errors_are_reported():
    with pytest.raises(ChipError, match="not the expected hardware"):
        Chip(FakeRegisters(identification=0))
    with pytest.raises(ChipError, match="read_error"):
        Chip(FakeRegisters(status=0b110)).candidates(1, 0)
    for token, position in ((INTERFACE["vocabulary"], 0), (-1, 0), (0, INTERFACE["context"])):
        with pytest.raises(ValueError):
            Chip(FakeRegisters()).candidates(token, position)
