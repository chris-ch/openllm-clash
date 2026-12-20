import pytest

from chip import BITS, ChipError
from memory_test import MOST, REGISTERS, TEST, MemoryTest, jobs, pass_cycles, wrong_beats


class FakeMemory:
    """Remembers the seed of each filled beat. Addresses wrap at `real` beats, as with a broken address line."""

    def __init__(self, real=2**40, status=1 << BITS["finished"]):
        self.real, self.status, self.content = real, status, {}
        self.values = {name: 0 for name in REGISTERS} | {"identification": TEST["identification"], "version": TEST["version"]}
        self.names = {address: name for name, address in REGISTERS.items()}

    def put(self, address, value):
        self.values[self.names[address]] = value

    def get(self, address):
        return self.values[self.names[address]]

    def wait(self):
        v = self.values
        places = range(v["first"], v["first"] + v["count"])
        if v["operation"] == TEST["operations"]["fill"]:
            self.content.update({place % self.real: (place, v["seed"]) for place in places})
        v["wrong"] = sum(self.content.get(place % self.real) != (place, v["seed"]) for place in places)
        v["status"] = self.status


def test_wrong_beats_are_counted():
    assert wrong_beats(MemoryTest(FakeMemory()), 6400, seed=5) == 0
    assert wrong_beats(MemoryTest(FakeMemory(real=60)), 6400, seed=5) == 40


def test_jobs_cover_everything_once():
    found = jobs(2**31)
    assert found[0] == (0, MOST) and all(0 < count <= MOST for _, count in found)
    assert [first + count for first, count in found] == [first for first, _ in found[1:]] + [2**25]


def test_errors_are_reported():
    with pytest.raises(ChipError, match="error"):
        MemoryTest(FakeMemory(status=0b110)).run("fill", 0, 1)
    fake = FakeMemory()
    fake.values["identification"] = 1
    with pytest.raises(ChipError, match="not the memory test"):
        MemoryTest(fake)


def test_slower_memory_makes_the_model_slower():
    assert pass_cycles(1) == 14.87e6
    assert pass_cycles(0.5) == pytest.approx(14.87e6 + 14_281_088)
