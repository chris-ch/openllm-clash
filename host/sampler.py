"""The random choice of the next token among the candidates of the chip, exactly as the chip itself makes it when it
writes on its own (OpenLLM.Sampler, and "Random choice" in doc/qwen3-numerics.md). So the same seed gives the same text,
whether the software or the chip chooses."""
import random
from dataclasses import dataclass, field

LARGEST_DISTANCE = 2**20 - 1  # gives the weight 0
# 2^(-i/256) with 20 fraction bits
POWERS = [int(2 ** (20 - i / 256) + 0.5) for i in range(257)]


def weight(distance):
    """exp(-distance): distance S16.16 below 16, result U1.17. The table and the steps of OpenLLM.Exponential."""
    power = (distance * 94548 + 8192) >> 14
    index, rest = power >> 10 & 255, power & 1023
    entry = POWERS[index]
    mantissa = entry - (((entry - POWERS[index + 1]) * rest + 512) >> 10)
    return ((mantissa << 1 >> 3 + (power >> 18)) + 1) >> 1


def next_random(state):
    """xorshift32"""
    state ^= state << 13 & 0xFFFFFFFF
    state ^= state >> 17
    return state ^ state << 5 & 0xFFFFFFFF


@dataclass
class Sampler:
    """Temperature 0 always takes the best candidate. Otherwise the choice is among the best candidates that together
    reach the probability `top_p`."""
    temperature: float = 0.6
    top_p: float = 0.95
    seed: int | None = None
    state: int = field(init=False)

    def __post_init__(self):
        if not 0 <= self.top_p <= 1 or self.temperature < 0:
            raise ValueError(f"temperature {self.temperature}, top p {self.top_p}")
        # Spread over all bits: the first numbers after a small state are small.
        self.state = random.Random(self.seed).getrandbits(32) or 1

    @property
    def scale(self):
        """1 / temperature in U8.8, as the chip takes it."""
        return min(65535, round(256 / self.temperature)) if self.temperature else 0

    @property
    def share(self):
        """top p in 65,535ths"""
        return round(self.top_p * 65535)

    def weights(self, candidates):
        best = candidates[0].logit
        return [weight(min(LARGEST_DISTANCE, (best - c.logit) * self.scale)) for c in candidates]

    def choice(self, candidates):
        """Candidates best first, as the chip gives them."""
        self.state = next_random(self.state)
        if not (self.scale and self.share and len(candidates) > 1):
            return candidates[0].token
        weights = self.weights(candidates)
        total, before, kept = sum(weights), 0, 0
        for w in weights:
            if before * 65535 < self.share * total:
                kept += w
            before += w
        target, before = (self.state >> 16) * kept >> 16, 0
        for candidate, w in zip(candidates, weights):
            if before + w > target:
                return candidate.token
            before += w
        return candidates[0].token
