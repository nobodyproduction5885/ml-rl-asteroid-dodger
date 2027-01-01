"""Compare DQN rewards with separate training, validation and test seeds."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import dodge_lab as lab  # noqa: E402
from src.asteroid_game.dqn_model import DQN, DQNAgent  # noqa: E402
from src.asteroid_game.env import AsteroidDodgerEnv  # noqa: E402

ARMS = ("scaled", "shaped")
PLANNER = lab.Policy(18, 12)
HORIZON = 16


def sensors(env: AsteroidDodgerEnv) -> np.ndarray:
    """Imminence of visible hits at nearby horizontal positions."""
    # One position per player-speed increment, centered on the ship.
    # Retain the existing network's input width at each difficulty.
    n = env.num_asteroids
    step = env.player_speed
    origin = env.player_x - n * step
    readings = [0.0] * (2 * n + 1)
    for i in range(len(readings)):
        if not 0 <= origin + i * step <= env.width - env.player_width:
            readings[i] = 1.0
    for rock in env.asteroids:
        bottom = rock.y + env.asteroid_radius
        if (
            rock.y < 0
            or bottom + env.asteroid_speed >= env.player_y + env.player_height
        ):
            continue
        arrival = max(1, (env.player_y - bottom) // env.asteroid_speed + 1)
        if arrival > HORIZON:
            continue
        risk = (HORIZON + 1 - arrival) / HORIZON
        # The simulator tests strict horizontal overlap of the bottom point.
        first = max(0, (rock.x - env.player_width - origin) // step + 1)
        last = min(2 * n, (rock.x - origin - 1) // step)
        for i in range(first, last + 1):
            readings[i] = max(readings[i], risk)
    return np.asarray(readings, dtype=np.float32)


def learning_reward(reward: float, state: np.ndarray, action: int, arm: str) -> float:
    if arm not in ARMS:
        raise ValueError("Unknown reward variant")
    value = reward / 100.0
    if arm == "shaped":
        index = len(state) // 2 + (0, -1, 1)[action]
        value -= 0.1 * float(state[index]) + 0.002 * (action != 0)
    return value


class SensorPolicy:
    def __init__(self, model: DQN):
        self.model = model.eval()

    @torch.inference_mode()
    def act(self, env: AsteroidDodgerEnv) -> int:
        return int(self.model(torch.from_numpy(sensors(env))).argmax().item())


def split_seeds(seed: int, size: int) -> tuple[list[int], list[int], list[int]]:
    if not 0 <= seed <= 2**31 or not 1 <= size <= 50:
        raise ValueError("Use seed 0..2147483648 and size 1..50")
    return (
        list(range(seed, seed + 3)),
        list(range(seed + 3, seed + 11)),
        list(range(seed + 11, seed + 11 + size)),
    )


def restore(path: Path, width: int, digest: str) -> SensorPolicy:
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Checkpoint digest mismatch")
    # Creating an evaluator must not advance the training RNG.
    with torch.random.fork_rng(devices=[]):
        model = DQN(width, 3)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite checkpoint")
    return SensorPolicy(model)


def rank(record: dict) -> tuple:
    stats = record["validation"]
    return (
        -stats["clears"],
        -stats["reward"],
        stats["moves"],
        record["episode"],
        record["seed"],
    )


def train(
    run: Path,
    level: str,
    arm: str,
    seed: int,
    validation: list[int],
    checkpoints: tuple[int, ...],
) -> dict:
    torch.set_num_threads(1)
    count, speed = lab.LEVELS[level]
    env = AsteroidDodgerEnv(
        **lab.ARENA, num_asteroids=count, asteroid_speed=speed, seed=seed
    )
    agent = DQNAgent(
        env,
        seed=seed,
        device="cpu",
        gamma=0.90,
        epsilon_decay=20,
        max_grad_norm=10,
        batch_size=64,
    )
    records = []
    for episode in range(1, checkpoints[-1] + 1):
        # Restart on the same layout in each arm regardless of earlier deaths.
        env = AsteroidDodgerEnv(
            **lab.ARENA,
            num_asteroids=count,
            asteroid_speed=speed,
            seed=((seed + 1) << 32) + episode,
        )
        state = sensors(env)
        epsilon = agent.epsilon(episode - 1)
        done = False
        while not done:
            action = agent.select_action(state, epsilon)
            _, reward, done, _ = env.step(action)
            following = sensors(env)
            agent.replay_buffer.push(
                state,
                action,
                learning_reward(reward, state, action, arm),
                following,
                done,
            )
            state = following
            agent.total_env_steps += 1
            if agent.total_env_steps % 8 == 0:
                loss = agent.update()
                if loss is not None and not np.isfinite(loss):
                    raise ValueError("Non-finite training loss")
        if episode % 4 == 0:
            agent.target_net.load_state_dict(agent.policy_net.state_dict())
        if episode not in checkpoints:
            continue
        if not agent.updates:
            raise RuntimeError("No gradient updates completed")
        path = run / f"{level}-{arm}-{seed}-{episode}.pth"
        torch.save(agent.policy_net.state_dict(), path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        policy = restore(path, agent.input_dim, digest)
        stats = lab.summary([lab.play(level, trial, policy) for trial in validation])
        records.append(
            dict(
                seed=seed,
                episode=episode,
                validation=stats,
                file=path.name,
                sha256=digest,
                steps=agent.total_env_steps,
                updates=agent.updates,
            )
        )
    print(
        level,
        arm,
        seed,
        "validation clears",
        [c["validation"]["clears"] for c in records],
        flush=True,
    )
    return dict(seed=seed, checkpoints=records, best=min(records, key=rank))


def campaign(parent: Path, seed: int, size: int, workers: int = 1) -> Path:
    seeds, validation, holdout = split_seeds(seed, size)
    checkpoints = (32, 48, 72)
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    training = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {
            (level, arm, start): pool.submit(
                train, run, level, arm, start, validation, checkpoints
            )
            for level in lab.LEVELS
            for arm in ARMS
            for start in seeds
        }
        for level in lab.LEVELS:
            training[level] = {}
            for arm in ARMS:
                runs = [jobs[level, arm, start].result() for start in seeds]
                best = min(runs, key=lambda r: rank(r["best"]))["best"]
                training[level][arm] = dict(runs=runs, chosen=best)

    # All model choices are frozen before the first test episode.
    cases = []
    for level in lab.LEVELS:
        players = {"random": None, "baseline": PLANNER}
        for arm in ARMS:
            group = training[level][arm]
            for record in group["runs"]:
                best = record["best"]
                policy = restore(
                    run / best["file"], 1 + 2 * lab.LEVELS[level][0], best["sha256"]
                )
                if record["seed"] == group["chosen"]["seed"]:
                    players[arm] = policy
                record["test"] = lab.summary(
                    [lab.play(level, t, policy) for t in holdout]
                )
            group["mean_clears"] = mean(r["test"]["clears"] for r in group["runs"])
        for trial in holdout:
            results = {
                name: lab.play(level, trial, policy, record=name != "random")
                for name, policy in players.items()
            }
            cases.append(dict(level=level, seed=trial, results=results))
    scores = {
        name: lab.summary([case["results"][name] for case in cases])
        for name in cases[0]["results"]
    }
    data = dict(
        schema=3,
        arena=lab.ARENA,
        levels=lab.LEVELS,
        training=training,
        training_seeds=seeds,
        validation=validation,
        holdout=holdout,
        baseline=asdict(PLANNER),
        cases=cases,
        scores=scores,
        source=dict(
            **lab.source_info(Path(__file__)),
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
            threads=torch.get_num_threads(),
            workers=workers,
        ),
    )
    lab.save_review(data, run)
    print(scores)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=72001)
    parser.add_argument("--size", type=int, default=24)
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_train_campaign.py")],
        cwd=ROOT,
        check=True,
    )
    print(campaign(args.output, args.seed, args.size, args.workers) / "review.html")


if __name__ == "__main__":
    main()
