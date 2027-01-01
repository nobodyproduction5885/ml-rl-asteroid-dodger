"""Compare shuffled, staged and teacher-guided DQNs on three flight patterns."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from random import Random

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import dodge_lab as lab  # noqa: E402
from scripts import train_campaign as dqn  # noqa: E402
from src.asteroid_game.env import Asteroid, AsteroidDodgerEnv  # noqa: E402

MODES = ("shuffled", "staged", "guided")
PATTERNS = ("Storm", "Gates", "Slalom")
CHECKPOINTS = (32, 64, 96)
SPEED = {"Warmup": 5, "Storm": 11, "Gates": 10, "Slalom": 13}
COUNT = 12
WIDTH = 1 + 2 * COUNT
START_Y = -58


def rows(pattern: str, seed: int) -> list[list[int]]:
    """Build synchronized waves before play, independently of ship actions."""
    rng = Random(seed)
    center = lab.ARENA["width"] // 2
    direction = rng.choice((-1, 1))
    wide = pattern == "Gates"
    half = 55 if wide else 40
    edge = lab.ARENA["asteroid_radius"]
    far = lab.ARENA["width"] - edge
    # One spare wave allows a respawn on the final tick.
    period = (lab.ARENA["height"] + edge - START_Y) // SPEED[pattern] + 1
    waves = []
    for _ in range(1 + lab.ARENA["max_timesteps"] // period):
        if wide:
            shift = rng.choice((-1, 1)) * rng.randrange(35, 51, 5)
            if not 155 <= center + shift <= 285:
                shift = -shift
            center += shift
        else:
            center = lab.ARENA["width"] // 2 + direction * rng.randrange(25, 36, 5)
            direction *= -1
        # Five intervals on each side are narrower than the ship. Only
        # the center opening is traversable, including at the two walls.
        left, right = center - half, center + half
        waves.append(
            [edge + (left - edge) * i // 5 for i in range(6)]
            + [right + (far - right) * i // 5 for i in range(6)]
        )
    return waves


class WaveRock(Asteroid):
    def __init__(self, column: tuple[int, ...]):
        self.positions = iter(column)
        super().__init__(next(self.positions), START_Y)

    def respawn(self, rng: Random, width: int, height: int, radius: int) -> None:
        self.x, self.y = next(self.positions), START_Y


class WaveArena(AsteroidDodgerEnv):
    def __init__(self, pattern: str, seed: int):
        self.waves = rows(pattern, seed)
        super().__init__(
            **lab.ARENA, num_asteroids=COUNT, asteroid_speed=SPEED[pattern], seed=seed
        )

    def reset(self):
        self.columns = zip(*self.waves, strict=True)
        return super().reset()

    def _create_asteroid(self) -> Asteroid:
        return WaveRock(next(self.columns))


def arena(pattern: str, seed: int) -> AsteroidDodgerEnv:
    if pattern in ("Gates", "Slalom"):
        return WaveArena(pattern, seed)
    return AsteroidDodgerEnv(
        **lab.ARENA, num_asteroids=COUNT, asteroid_speed=SPEED[pattern], seed=seed
    )


def schedule(mode: str, seed: int) -> list[tuple[str, int]]:
    if mode not in MODES:
        raise ValueError("Unknown training mode")
    stages = ("Warmup", *PATTERNS)
    order = [p for p in stages for _ in range(16)] + list(stages) * 8
    layouts = [(p, ((seed + 1) << 32) + i) for i, p in enumerate(order, 1)]
    if mode == "shuffled":
        Random(seed).shuffle(layouts)
    return layouts


def evaluate(policy: lab.Controller, seeds: list[int]) -> dict:
    return lab.summary(
        [lab.rollout(arena(p, s), s, policy) for p in PATTERNS for s in seeds]
    )


def advice(mode: str, episode: int) -> float:
    return 0.75 * (65 - episode) / 64 if mode == "guided" and episode <= 64 else 0.0


def train(run: Path, mode: str, seed: int, validation: list[int]) -> dict:
    torch.set_num_threads(1)
    agent = dqn.DQNAgent(
        arena("Storm", seed),
        seed=seed,
        device="cpu",
        gamma=0.90,
        epsilon_decay=20,
        max_grad_norm=10,
        batch_size=64,
    )
    teacher_rng = Random(seed)
    records = []
    assisted = 0
    for episode, (pattern, layout) in enumerate(schedule(mode, seed), 1):
        env = arena(pattern, layout)
        state = dqn.sensors(env)
        guidance = advice(mode, episode)
        epsilon = agent.epsilon(episode - 1)
        done = False
        while not done:
            action = agent.select_action(state, epsilon)
            if guidance:
                expert = dqn.PLANNER.act(env)
                if teacher_rng.random() < guidance:
                    action = expert
                    assisted += 1
            _, reward, done, _ = env.step(action)
            following = dqn.sensors(env)
            target = dqn.learning_reward(reward, state, action, "shaped")
            if guidance and action != expert:
                target -= 0.08
            agent.replay_buffer.push(state, action, target, following, done)
            state = following
            agent.total_env_steps += 1
            if agent.total_env_steps % 8 == 0:
                loss = agent.update()
                if loss is not None and not isfinite(loss):
                    raise ValueError("Non-finite loss")
        if episode % 4 == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
        if episode in CHECKPOINTS:
            path = run / f"{mode}-{seed}-{episode}.pth"
            torch.save(agent.policy_net.state_dict(), path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            policy = dqn.restore(path, WIDTH, digest)
            stats = evaluate(policy, validation)
            records.append(
                dict(
                    seed=seed,
                    episode=episode,
                    validation=stats,
                    file=path.name,
                    sha256=digest,
                    steps=agent.total_env_steps,
                    updates=agent.updates,
                    assisted=assisted,
                )
            )
            print(
                mode,
                seed,
                episode,
                "validation clears",
                stats["clears"],
                "/",
                stats["episodes"],
                flush=True,
            )
    return dict(seed=seed, checkpoints=records, best=min(records, key=dqn.rank))


def campaign(parent: Path, seed: int, size: int, workers: int) -> Path:
    seeds, validation, holdout = dqn.split_seeds(seed, size)
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    training = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            (mode, start): pool.submit(train, run, mode, start, validation)
            for mode in MODES
            for start in seeds
        }
        for mode in MODES:
            runs = [jobs[mode, start].result() for start in seeds]
            chosen = min((r["best"] for r in runs), key=dqn.rank)
            training[mode] = dict(runs=runs, chosen=chosen)

    players = {"random": None, "baseline": dqn.PLANNER}
    for mode, group in training.items():
        for record in group["runs"]:
            best = record["best"]
            policy = dqn.restore(run / best["file"], WIDTH, best["sha256"])
            record["test"] = evaluate(policy, holdout)
            if group["chosen"]["file"] == best["file"]:
                players[mode] = policy
    cases = []
    for pattern in PATTERNS:
        for trial in holdout:
            results = {
                name: lab.rollout(
                    arena(pattern, trial), trial, policy, record=name != "random"
                )
                for name, policy in players.items()
            }
            cases.append(dict(level=pattern, seed=trial, results=results))
    scores = {
        name: lab.summary([c["results"][name] for c in cases]) for name in players
    }
    by_pattern = {
        p: {
            name: lab.summary([c["results"][name] for c in cases if c["level"] == p])
            for name in players
        }
        for p in PATTERNS
    }
    data = dict(
        schema=4,
        arena=lab.ARENA,
        training=training,
        training_seeds=seeds,
        validation=validation,
        holdout=holdout,
        baseline=asdict(dqn.PLANNER),
        cases=cases,
        scores=scores,
        by_pattern=by_pattern,
        source=dict(
            **lab.source_info(Path(__file__), Path(dqn.__file__)),
            torch=torch.__version__,
            numpy=np.__version__,
            workers=workers,
        ),
    )
    lab.save_review(data, run)
    print(scores)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=96001)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_storm_curriculum.py")],
        cwd=ROOT,
        check=True,
    )
    print(campaign(args.output, args.seed, args.size, args.workers) / "review.html")


if __name__ == "__main__":
    main()
