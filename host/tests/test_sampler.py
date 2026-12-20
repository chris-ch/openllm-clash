from collections import Counter
from math import exp, log

import pytest

from chip import FRACTION, Candidate
from sampler import Sampler


def candidates(*probabilities):
    return [Candidate(100 + i, round(log(p) * FRACTION * 8)) for i, p in enumerate(probabilities)]  # for temperature 8


def test_temperature_0_takes_the_best():
    assert {Sampler(temperature=0).choice(candidates(0.5, 0.4, 0.1)) for _ in range(50)} == {100}


def test_probabilities_follow_temperature_and_top_p():
    found = Sampler(temperature=8, top_p=1).probabilities(candidates(0.5, 0.3, 0.2))
    assert found == pytest.approx([0.5, 0.3, 0.2], abs=1e-3)
    # The smallest group that reaches 0.75 has two members.
    assert Sampler(temperature=8, top_p=0.75).probabilities(candidates(0.5, 0.3, 0.2)) == pytest.approx([0.625, 0.375], abs=1e-3)
    assert Sampler(temperature=1, top_p=0.01).probabilities(candidates(0.5, 0.5)) == [1]
    colder = Sampler(temperature=1, top_p=1).probabilities([Candidate(0, 0), Candidate(1, -FRACTION)])
    assert colder[1] / colder[0] == pytest.approx(exp(-1))


def test_choices_have_the_right_frequencies_and_can_be_repeated():
    sampler, offered = Sampler(temperature=8, top_p=1, seed=1), candidates(0.5, 0.3, 0.2)
    counts = Counter(sampler.choice(offered) for _ in range(20000))
    assert [counts[100 + i] / 20000 for i in range(3)] == pytest.approx([0.5, 0.3, 0.2], abs=0.02)
    first, second = (Sampler(seed=5) for _ in range(2))
    assert [first.choice(offered) for _ in range(50)] == [second.choice(offered) for _ in range(50)]
