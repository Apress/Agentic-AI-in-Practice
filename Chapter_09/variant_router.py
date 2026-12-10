# variant_router.py
import random

class ThompsonRouter:
    def __init__(self, variants: list[str], baseline: str,
                 min_baseline_share: float = 0.1):
        self.stats = {v: [0, 0] for v in variants}  # [s, f]
        self.baseline = baseline
        self.floor = min_baseline_share

    def choose(self) -> str:
        if random.random() < self.floor:
            return self.baseline       # keep a live comparison
        draws = {v: random.betavariate(1 + s, 1 + f)
                 for v, (s, f) in self.stats.items()}
        return max(draws, key=draws.get)

    def feedback(self, variant: str, success: bool) -> None:
        self.stats[variant][0 if success else 1] += 1

    def posterior_mean(self) -> dict[str, float]:
        return {v: (1 + s) / (2 + s + f)
                for v, (s, f) in self.stats.items()}
