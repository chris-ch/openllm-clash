"""Generates tokens with the chip and remembers what its K and V cache contains."""
from chip import INTERFACE, PASS
from guesser import Guesser


class Conversation:
    def __init__(self, chip, sampler, stop_tokens, context=INTERFACE["context"], guessing=True, on_chip=False):
        """With `on_chip`, the chip chooses and writes on its own, without guessing; the text is the same."""
        self.chip, self.sampler, self.stop_tokens, self.context = chip, sampler, stop_tokens, context
        self.guessing, self.on_chip = guessing and not on_chip, on_chip
        self.cached = []  # the token at each position of the cache

    def answer(self, prompt, limit=None, progress=lambda done, total: None):
        """Yield the tokens after the prompt, until a stop token, the limit or the end of the context."""
        if not prompt:
            raise ValueError("the prompt is empty")
        if len(prompt) > self.context:
            raise ValueError(f"the prompt has {len(prompt)} tokens, more than {self.context}")
        # What the cache already contains stays. The last token always runs, because its candidates are needed.
        same = 0
        while same < min(len(self.cached), len(prompt) - 1) and self.cached[same] == prompt[same]:
            same += 1
        del self.cached[same:]
        for position in range(same, len(prompt), PASS):
            progress(position - same, len(prompt) - same)
            tokens = prompt[position:position + PASS]
            if self.on_chip and position + PASS >= len(prompt):
                progress(len(prompt) - same, len(prompt) - same)
                yield from self.written_on_chip(tokens, position, limit)
                return
            candidates = self.chip.candidates(tokens, position, wanted=position + PASS >= len(prompt))[-1:]
            self.cached += tokens
        progress(len(prompt) - same, len(prompt) - same)

        guesser, guesses, count = Guesser(prompt), [], 0
        while True:
            # Every choice is made from the candidates after the tokens really chosen so far. The candidates after a guess
            # count only if the guess was chosen too, so guessing never changes the text.
            for best, guess in zip(candidates, guesses + [None]):
                if count == limit:
                    return
                token = self.sampler.choice(best)
                if token in self.stop_tokens:
                    return
                guesser.add(token)
                if token == guess:
                    self.cached.append(token)
                yield token
                count += 1
                if token != guess:
                    break
            if count == limit or len(self.cached) == self.context:
                return
            room = self.context - len(self.cached) - 1
            guesses = guesser.guesses(min(room, limit - count - 1) if limit else room) if self.guessing else []
            candidates = self.chip.candidates([token] + guesses, len(self.cached))
            self.cached.append(token)

    def written_on_chip(self, tokens, position, limit):
        """The last tokens of the prompt, then what the chip writes on its own. The last token it writes has not gone
        through the model."""
        written, most = [], self.context - position - len(tokens) + 1  # the last one does not go through the model
        try:
            for token in self.chip.write(tokens, position, self.sampler, most if limit is None else min(limit, most),
                                         sorted(self.stop_tokens)):
                written.append(token)
                if token not in self.stop_tokens:
                    yield token
        finally:
            self.cached += tokens + written[:-1]
