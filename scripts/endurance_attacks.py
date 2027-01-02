"""Fit two stochastic encounter generators against a frozen selector."""

from random import Random

import numpy as np

from scripts import qualify as q

FAMILIES = ("pincer", "veil")
ROUNDS, POPULATION, TRIALS = 5, 12, 8
LIMIT = 1024


class Attack(q.Stream):
    """Bias spawn draws only. No access to actions or the future layout."""

    def __init__(self, seed, family, params):
        super().__init__(seed)
        if (
            family not in FAMILIES
            or len(params) != 5
            or not all(0 <= v <= 1 for v in params)
        ):
            raise ValueError("Invalid attack distribution")
        self.family, self.params = family, params

    def supply(self):
        rng = self.rng
        center, radius, speed, focus, bias = self.params
        while len(self.pending) < 288 * q.DRAW.size:
            # Retain a uniform background so a controller cannot rely on
            # empty edges. Keep both velocity components in the game range.
            x, y, vy = rng.randint(12, 428), rng.randint(-320, -12), rng.randint(7, 15)
            vx = rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
            if rng.random() < 0.25 + 0.55 * bias:
                side = rng.choice((-1, 1))
                vy = rng.randint(7 + round(7 * speed), 15)
                y = -rng.randint(12, 320 - round(250 * focus))
                if self.family == "pincer":
                    x = round(140 + 160 * center + side * (45 + 120 * radius))
                    vx = -side * rng.choice((2, 3, 4))
                else:
                    # Start in a tunable band near the moving mask.
                    x = round(60 + 210 * center + side * radius * 100)
                    vx = rng.choice((1, 2, 3, 4))
                x = q.e.motion.reflected(x + rng.randint(-40, 40))
            self.pending.extend(q.DRAW.pack(x, y, vx, vy))
        return self.pending


def train(family, first, simulate):
    """Cross-entropy search on common random numbers within each round."""
    rng = Random(first)
    mean, spread = np.full(5, 0.5), np.full(5, 0.3)
    history = []
    for i in range(ROUNDS):
        seeds = list(range(first + TRIALS * i, first + TRIALS * (i + 1)))
        population = []
        for _ in range(POPULATION):
            params = np.clip(
                [rng.gauss(m, s) for m, s in zip(mean, spread)], 0, 1
            ).tolist()
            rows = simulate(seeds, lambda seed, p=params: Attack(seed, family, p))
            # Index 1 is the verified incumbent. Never train against a challenger.
            pilot = q.summary(rows, 1)
            bonus = 0 if family == "pincer" else LIMIT * pilot["late"] / (2 * TRIALS)
            population.append(
                {
                    "params": params,
                    "objective": pilot["mean"] - bonus,
                    "champion": pilot,
                }
            )
        population.sort(key=lambda p: p["objective"])
        elite = np.array([p["params"] for p in population[:3]])
        mean = 0.25 * mean + 0.75 * elite.mean(axis=0)
        spread = np.maximum(0.07, elite.std(axis=0))
        history.append({"seeds": seeds, "best": population[0], "mean": mean.tolist()})
    return {
        "family": family,
        "population": POPULATION,
        "generations": history,
        "params": mean.tolist(),
    }
