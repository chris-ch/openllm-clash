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


class WritingRegisters(FakeRegisters):
    """Hardware that writes the given tokens on its own, a few at each wait, while there is room in the answer."""

    def __init__(self, tokens, burst):
        super().__init__()
        self.tokens, self.burst, self.halted = tokens, burst, False

    def put(self, address, value):
        if address == REGISTERS["status"]:
            self.values[address] = self.values.get(address, 0) & ~value
            return
        super().put(address, value)
        if address == REGISTERS["control"]:
            if value >> BITS["start"] & 1:
                self.values.update({REGISTERS["written"]: 0, REGISTERS["status"]: 1, REGISTERS["seed"]: 77})
            self.halted |= bool(value >> BITS["halt"] & 1)

    def wait(self):
        written, status = self.values[REGISTERS["written"]], self.values[REGISTERS["status"]]
        if status & (1 << BITS["finished"] | 1 << BITS["news"]):
            return
        room = INTERFACE["answer"] - (written - self.values[REGISTERS["taken"]])
        for token in self.tokens[written:written + min(self.burst, room, 1 if self.halted else room)]:
            self.values[REGISTERS["answer"] + 4 * (written % INTERFACE["answer"])] = token
            written += 1
        self.values[REGISTERS["written"]] = written
        over = written == len(self.tokens) or self.halted
        self.values[REGISTERS["status"]] = (0 if over else 1) | 1 << BITS["news"] | over << BITS["finished"]
        self.values[REGISTERS["cycles"]] = 1000


class FixedSampler:
    scale, share, state = 300, 60000, 5


def test_the_chip_writes_on_its_own_and_its_answer_is_read_in_turn():
    tokens = list(range(1000, 2300))
    registers = WritingRegisters(tokens, burst=200)
    chip, sampler = Chip(registers), FixedSampler()
    assert list(chip.write([7, 8], 40, sampler, 1300, [151645, 151643])) == tokens
    values = registers.values
    assert [values[REGISTERS["stops"] + 4 * i] for i in range(4)] == [0x80000000 | 151645, 0x80000000 | 151643, 0, 0]
    assert (values[REGISTERS["limit"]], values[REGISTERS["sampling"]], values[REGISTERS["taken"]]) == (1300, 60000 << 16 | 300, 1300)
    assert registers.started[-1][:2] == (40, 1 << BITS["writing"] | 0x11C00)
    assert sampler.state == 77 and chip.cycles == 1000


def test_an_early_stop_halts_the_chip():
    registers = WritingRegisters(list(range(100)), burst=10)
    chip = Chip(registers)
    answer = chip.write([7], 40, FixedSampler(), 100, [])
    assert [next(answer) for _ in range(15)] == list(range(15))
    answer.close()
    assert registers.halted and registers.values[REGISTERS["status"]] == 0
