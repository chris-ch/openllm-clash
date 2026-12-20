"""Guesses the next tokens: what followed the last time the latest tokens appeared. The chip checks the guesses in the
same pass, so a wrong one costs little time and never changes the text."""
LONGEST = 3  # tokens to compare
MOST = 3     # tokens to guess, so that they fill a pass


class Guesser:
    def __init__(self, tokens=()):
        self.tokens = []
        self.followers = {}  # some tokens in a row -> index of the token after their last occurrence
        for token in tokens:
            self.add(token)

    def add(self, token):
        for length in range(1, min(LONGEST, len(self.tokens)) + 1):
            self.followers[tuple(self.tokens[-length:])] = len(self.tokens)
        self.tokens.append(token)

    def guesses(self, most=MOST):
        """After a match of a single token only one guess, because more are rarely right."""
        for length in range(min(LONGEST, len(self.tokens)), 0, -1):
            start = self.followers.get(tuple(self.tokens[-length:]))
            if start is not None:
                return self.tokens[start:start + max(0, min(most, MOST if length > 1 else 1))]
        return []
