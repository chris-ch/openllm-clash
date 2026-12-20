from guesser import Guesser


def test_it_copies_what_followed_the_longest_match():
    assert Guesser([1, 2, 3, 4, 5, 6, 1, 2]).guesses() == [3, 4, 5]
    # 9, 2 came last before 7, although 2 alone was followed by 8 later.
    assert Guesser([9, 2, 7, 5, 6, 3, 2, 8, 9, 2]).guesses() == [7, 5, 6]


def test_a_single_token_gives_one_guess():
    assert Guesser([1, 2, 3, 4, 1]).guesses() == [2]


def test_the_last_occurrence_counts():
    assert Guesser([1, 2, 3, 1, 2, 4, 1, 2]).guesses() == [4, 1, 2]


def test_there_are_never_more_guesses_than_allowed_or_known():
    guesser = Guesser([1, 2, 3, 4, 5, 1, 2])
    assert [guesser.guesses(most) for most in (-1, 0, 1, 2, 9)] == [[], [], [3], [3, 4], [3, 4, 5]]
    assert Guesser([7, 7, 7]).guesses() == [7]
    assert Guesser([1, 2, 3]).guesses() == Guesser().guesses() == []
