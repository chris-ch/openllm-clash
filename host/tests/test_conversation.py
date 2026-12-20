import pytest

from chip import Candidate
from conversation import Conversation
from sampler import Sampler

STOP = 99


class CountingChip:
    """The best next token is the sum of the tokens in the cache so far, so any wrong cache content shows."""

    def __init__(self, stop_at=STOP):
        self.cache, self.calls, self.stop_at = {}, [], stop_at

    def candidates(self, token, position, wanted=True):
        self.cache[position] = token
        self.calls.append((token, position, wanted))
        total = sum(self.cache[i] for i in range(position + 1))
        return [Candidate(STOP if total >= self.stop_at else total, 10)] if wanted else []


def conversation(chip, context=100):
    return Conversation(chip, Sampler(temperature=0), {STOP}, context)


def test_it_writes_until_the_stop_token():
    chip = CountingChip(stop_at=60)
    assert list(conversation(chip).answer([1, 2, 3])) == [6, 12, 24, 48]
    assert chip.calls == [(1, 0, False), (2, 1, False), (3, 2, True), (6, 3, True), (12, 4, True), (24, 5, True), (48, 6, True)]


def test_it_stops_at_the_limit_without_running_the_last_token():
    chip = CountingChip()
    assert list(conversation(chip).answer([1, 2, 3], limit=2)) == [6, 12]
    assert len(chip.calls) == 4


def test_it_stops_at_the_end_of_the_context():
    chip = CountingChip(stop_at=10**9)
    answer = list(conversation(chip, context=8).answer([1, 2, 3]))
    assert max(position for _, position, _ in chip.calls) == 7 and len(answer) == 6


def test_it_reuses_what_the_cache_already_contains():
    chip = CountingChip()
    talk = conversation(chip)
    list(talk.answer([1, 2, 3]))
    chip.calls.clear()
    # Positions 0 to 3 are the same; the rest of the old answer is overwritten.
    assert list(talk.answer([1, 2, 3, 6, 5, 1], limit=1)) == [18]
    assert chip.calls == [(5, 4, False), (1, 5, True)]
    chip.calls.clear()
    assert list(talk.answer([1, 2, 3, 6, 5, 1], limit=1)) == [18]
    assert chip.calls == [(1, 5, True)]


def test_impossible_prompts_are_refused():
    for prompt in ([], [1] * 101):
        with pytest.raises(ValueError):
            list(conversation(CountingChip()).answer(prompt))
