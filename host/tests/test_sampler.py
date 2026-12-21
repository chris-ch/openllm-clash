from collections import Counter
from math import exp, log

import pytest

from chip import FRACTION, Candidate
from sampler import LARGEST_DISTANCE, Sampler, next_random, weight


def candidates(*probabilities):
    return [Candidate(100 + i, round(log(p) * FRACTION * 8)) for i, p in enumerate(probabilities)]  # for temperature 8


def test_weights_follow_the_exponential():
    assert weight(0) == 2**17 and weight(LARGEST_DISTANCE) == 0
    for distance in (1, 1000, 65536, 300000, 800000):
        assert weight(distance) == pytest.approx(exp(-distance / 65536) * 2**17, abs=2)


def test_temperature_0_takes_the_best():
    assert {Sampler(temperature=0).choice(candidates(0.5, 0.4, 0.1)) for _ in range(50)} == {100}


def test_settings_as_the_chip_takes_them():
    sampler = Sampler(0.6, 0.95)
    assert (sampler.scale, sampler.share) == (427, 62258)
    assert (Sampler(0, 1).scale, Sampler(0, 1).share) == (0, 65535)
    with pytest.raises(ValueError):
        Sampler(0.6, 1.5)


def test_choices_have_the_right_frequencies_and_can_be_repeated():
    sampler, offered = Sampler(temperature=8, top_p=1, seed=1), candidates(0.5, 0.3, 0.2)
    counts = Counter(sampler.choice(offered) for _ in range(20000))
    assert [counts[100 + i] / 20000 for i in range(3)] == pytest.approx([0.5, 0.3, 0.2], abs=0.02)
    first, second = (Sampler(seed=5) for _ in range(2))
    assert [first.choice(offered) for _ in range(50)] == [second.choice(offered) for _ in range(50)]


def test_only_the_best_that_reach_top_p_are_kept():
    # The smallest group that reaches 0.75 has two members, the one for 0.45 only one.
    assert {Sampler(8, 0.75, seed).choice(candidates(0.5, 0.3, 0.2)) for seed in range(1, 300)} == {100, 101}
    assert {Sampler(8, 0.45, seed).choice(candidates(0.5, 0.3, 0.2)) for seed in range(1, 300)} == {100}


def test_random_numbers_are_those_of_the_chip():
    assert next_random(1) == 270369 and next_random(270369) == 67634689
    assert min(Sampler(seed=seed).state for seed in range(100)) > 2**24
