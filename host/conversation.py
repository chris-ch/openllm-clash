"""Generates tokens with the chip and remembers what its K and V cache contains."""
from chip import INTERFACE, PASS


class Conversation:
    def __init__(self, chip, sampler, stop_tokens, context=INTERFACE["context"]):
        self.chip, self.sampler, self.stop_tokens, self.context = chip, sampler, stop_tokens, context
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
            candidates = self.step(prompt[position:position + PASS], wanted=position + PASS >= len(prompt))
        progress(len(prompt) - same, len(prompt) - same)
        count = 0
        while limit is None or count < limit:
            token = self.sampler.choice(candidates)
            if token in self.stop_tokens:
                return
            yield token
            count += 1
            if count == limit or len(self.cached) == self.context:
                return
            candidates = self.step([token])

    def step(self, tokens, wanted=True):
        """Candidates after the last one of up to four tokens."""
        candidates = self.chip.candidates(tokens, len(self.cached), wanted)
        self.cached += tokens
        return candidates[-1]
