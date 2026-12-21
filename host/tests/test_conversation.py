import random

import pytest

from chip import INTERFACE, Candidate
from conversation import Conversation
from sampler import Sampler

STOP = 99


class CountingChip:
    """The best next token is the sum of the tokens in the cache so far, so any wrong cache content shows."""

    def __init__(self, stop_at=STOP):
        self.cache, self.calls, self.stop_at = {}, [], stop_at

    def candidates(self, tokens, position, wanted=True):
        self.calls.append((tokens, position, wanted))
        self.cache.update(enumerate(tokens, position))
        return [self.best(position + i) if wanted else [] for i in range(len(tokens))]

    def best(self, position):
        total = sum(self.cache[i] for i in range(position + 1))
        return [Candidate(STOP if total >= self.stop_at else total, 10)]


def conversation(chip, context=100):
    return Conversation(chip, Sampler(temperature=0), {STOP}, context)


def test_it_writes_until_the_stop_token():
    chip = CountingChip(stop_at=60)
    assert list(conversation(chip).answer([1, 2, 3])) == [6, 12, 24, 48]
    assert chip.calls == [([1, 2, 3], 0, True), ([6], 3, True), ([12], 4, True), ([24], 5, True), ([48], 6, True)]


def test_it_stops_at_the_limit_without_running_the_last_token():
    chip = CountingChip()
    assert list(conversation(chip).answer([1, 2, 3], limit=2)) == [6, 12]
    assert len(chip.calls) == 2


def test_a_long_prompt_takes_four_tokens_at_a_time():
    chip = CountingChip()
    assert list(conversation(chip).answer([1, 2, 3, 4, 5, 6], limit=1)) == [21]
    assert chip.calls == [([1, 2, 3, 4], 0, False), ([5, 6], 4, True)]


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
    assert chip.calls == [([5, 1], 4, True)]
    chip.calls.clear()
    assert list(talk.answer([1, 2, 3, 6, 5, 1], limit=1)) == [18]
    assert chip.calls == [([1], 5, True)]


def test_impossible_prompts_are_refused():
    for prompt in ([], [1] * 101):
        with pytest.raises(ValueError):
            list(conversation(CountingChip()).answer(prompt))


class BabblingChip:
    """Few different tokens, so that guesses are often right and often wrong. The candidates depend on everything in the
    cache up to their position, so any wrong cache content shows."""

    def __init__(self):
        self.cache, self.passes, self.sizes = {}, 0, set()

    def candidates(self, tokens, position, wanted=True):
        self.cache.update(enumerate(tokens, position))
        self.passes += 1
        self.sizes.add(len(tokens))
        return [self.best(position + i) if wanted else [] for i in range(len(tokens))]

    def best(self, position):
        state = hash(tuple(self.cache[i] for i in range(position + 1)))
        usual = (self.cache[position] + 1) % 6
        return [Candidate(usual, 600), Candidate((usual + state) % 6, 300), Candidate(STOP, -500)]


    def write(self, tokens, position, sampler, limit, stops):
        """As the chip writes on its own."""
        best, following = self.candidates(tokens, position)[-1], position + len(tokens)
        for count in range(1, limit + 1):
            token = sampler.choice(best)
            yield token
            if token in stops or count == limit or following == INTERFACE["context"]:
                return
            best = self.candidates([token], following)[0]
            following += 1


def test_guessing_and_writing_on_the_chip_never_change_the_text():
    accepted, sizes = 0, set()
    for seed in range(300):
        source, results = random.Random(seed), []
        turns = [([source.randrange(6) for _ in range(source.randint(1, 9))], source.choice([None, 1, 2, 5, 30])) for _ in range(3)]
        context = source.randint(40, 150)
        for guessing, on_chip in ((False, False), (True, False), (False, True)):
            chip = BabblingChip()
            talk = Conversation(chip, Sampler(0.6, 0.999, seed), {STOP}, context, guessing, on_chip)
            history, answers = [], []
            for question, limit in turns:
                history = (history + question)[:context]
                answers.append(list(talk.answer(history, limit)))
                history += answers[-1]
                assert talk.cached == [chip.cache[i] for i in range(len(talk.cached))] == history[:len(talk.cached)]
            results.append((answers, chip.passes))
            sizes |= chip.sizes if guessing else set()
        assert results[0][0] == results[1][0] == results[2][0]
        accepted += results[0][1] - results[1][1]
    assert accepted > 1000 and sizes == {1, 2, 3, 4}


def test_writing_on_the_chip_can_stop_early():
    chip = BabblingChip()
    talk = Conversation(chip, Sampler(0.6, 0.999, 1), {STOP}, 100, on_chip=True)
    answer = talk.answer([1, 2, 3, 4, 5])
    first = [next(answer) for _ in range(3)]
    answer.close()
    assert talk.cached == [1, 2, 3, 4, 5] + first[:2] == [chip.cache[i] for i in range(7)]
