"""The random choice of the next token among the candidates of the chip."""
import math
import random
from dataclasses import dataclass, field

from chip import FRACTION


@dataclass
class Sampler:
    """Temperature 0 always takes the best candidate. Otherwise the choice is among the most likely candidates that
    together reach the probability `top_p`."""
    temperature: float = 0.6
    top_p: float = 0.95
    seed: int | None = None
    source: random.Random = field(init=False)

    def __post_init__(self):
        self.source = random.Random(self.seed)

    def probabilities(self, candidates):
        """Of the candidates that can be chosen, best first."""
        weights = [math.exp((c.logit - candidates[0].logit) / FRACTION / self.temperature) for c in candidates]
        total, kept, reached = sum(weights), [], 0.0
        for weight in weights:
            kept.append(weight / total)
            reached += weight / total
            if reached >= self.top_p:
                break
        return [p / reached for p in kept]

    def choice(self, candidates):
        if self.temperature == 0:
            return candidates[0].token
        probabilities = self.probabilities(candidates)
        return self.source.choices([c.token for c in candidates[:len(probabilities)]], probabilities)[0]
