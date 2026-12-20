import pytest

from chip import BITS, ChipError
from memory_test import MOST, REGISTERS, TEST, MemoryTest, image_is_right, jobs, pass_cycles, wrong_beats
from model_image import description, known_description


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
        v["sum"] = 0xFFFFFFFF  # of each job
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


def test_sums_of_all_jobs_are_added():
    test = MemoryTest(FakeMemory())
    assert image_is_right(test, dict(size=64, sum=0xFFFFFFFF))
    assert image_is_right(test, dict(size=(MOST + 1) * 64, sum=0xFFFFFFFE))
    assert not image_is_right(test, dict(size=64, sum=0))


def test_the_model_file_is_described(tmp_path):
    path = tmp_path / "model.bin"
    path.write_bytes(bytes([1, 0, 0, 0, 2, 0, 0, 0, 255, 255, 255, 255]))
    assert description(path) == known_description(path) == dict(size=12, sum=2)
    path.with_suffix(".json").write_text('{"size": 5, "sum": 6}')
    assert known_description(path) == dict(size=5, sum=6)
