"""Generate, select and replay small policies in the real headless game."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from random import Random
from statistics import mean
from typing import Protocol

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.asteroid_game.env import Asteroid, AsteroidDodgerEnv  # noqa: E402
from src.asteroid_game.sweeps import load_hyperparameter_sweep  # noqa: E402

GRID = ROOT / "configs/sweeps/dodge-lab.json"
TEMPLATE = Path(__file__).with_suffix(".html")
ARENA = dict(width=440, height=320, asteroid_radius=12, max_timesteps=320)
LEVELS = {"Drift": (4, 5), "Rush": (8, 8), "Storm": (12, 11)}


@dataclass(frozen=True)
class Policy:
    lookahead: int
    margin: int
    timed_escape: bool = True

    def __post_init__(self) -> None:
        for value, low, high in ((self.lookahead, 1, 60), (self.margin, 0, 60)):
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Expected integer in [{low}, {high}], got {value!r}")

    def act(self, env: AsteroidDodgerEnv) -> int:
        """Check visible rocks that can cross the player's row in the window."""
        left = env.player_x
        right = left + env.player_width
        threats = []
        for rock in env.asteroids:
            if rock.y < 0:
                continue
            bottom = rock.y + env.asteroid_radius
            if bottom + env.asteroid_speed >= env.player_y + env.player_height:
                continue
            if bottom + self.lookahead * env.asteroid_speed <= env.player_y:
                continue
            threats.append(rock)
        close = [a for a in threats if left - self.margin < a.x < right + self.margin]
        if not close:
            return 0
        straight = self.straight_lane(env, threats)
        if straight is not None:
            return straight
        if self.timed_escape:
            return self.escape(env, threats)
        # Previous policy falls back to reacting to the closest rock.
        nearest = max(close, key=lambda a: a.y)
        return 1 if nearest.x >= (left + right) / 2 else 2

    def straight_lane(
        self, env: AsteroidDodgerEnv, threats: list[Asteroid]
    ) -> int | None:
        left = env.player_x
        right = left + env.player_width
        # Find the nearest reachable lane clear of the entire group.
        # Reject routes which cross a rock before reaching that lane.
        for steps in range(1, self.lookahead + 1):
            for action, dx in ((1, -env.player_speed), (2, env.player_speed)):
                target = left + steps * dx
                if not 0 <= target <= env.width - env.player_width:
                    continue
                if any(
                    target - self.margin < a.x < target + env.player_width + self.margin
                    for a in threats
                ):
                    continue
                if not any(
                    left + t * dx < a.x < right + t * dx
                    and env.player_y
                    < a.y + env.asteroid_radius + t * env.asteroid_speed
                    < env.player_y + env.player_height
                    for t in range(1, steps)
                    for a in threats
                ):
                    return action
        return None

    def escape(self, env: AsteroidDodgerEnv, threats: list[Asteroid]) -> int:
        """Find a survivable path when no straight route retains the margin."""
        # At each tick only the cheapest route to each x matters. Compare
        # movement counts, then prefer earlier movement and a stable tie break.
        routes = {env.player_x: (0, 0, 0)}
        horizon = min(self.lookahead, env.max_timesteps - env.timestep)
        for tick in range(1, horizon + 1):
            crossing = [
                rock.x
                for rock in threats
                if env.player_y
                < rock.y + env.asteroid_radius + tick * env.asteroid_speed
                < env.player_y + env.player_height
            ]
            following = {}
            for x, (moves, timing, first) in routes.items():
                for action, dx in enumerate((0, -env.player_speed, env.player_speed)):
                    target = min(max(0, x + dx), env.width - env.player_width)
                    if any(
                        target < rock < target + env.player_width for rock in crossing
                    ):
                        continue
                    cost = (
                        moves + bool(dx),
                        timing + (tick if dx else 0),
                        action if tick == 1 else first,
                    )
                    if target not in following or cost < following[target]:
                        following[target] = cost
            if not following:
                break
            routes = following
        return min(routes.values())[2]


BASELINE = Policy(14, 5, timed_escape=False)


def candidates(grid: Path) -> list[Policy]:
    sweep = load_hyperparameter_sweep(grid)
    if set(sweep.grid) != {"lookahead", "margin"} or sweep.defaults:
        raise ValueError("Use just the lookahead and margin grid axes")
    if len(sweep.grid["lookahead"]) * len(sweep.grid["margin"]) > 64:
        raise ValueError("Use at most 64 grid points")
    policies = [Policy(**run.parameters) for run in sweep.iter_runs()]
    if len(set(policies)) != len(policies):
        raise ValueError("Duplicate policies in grid")
    return policies


class Controller(Protocol):
    def act(self, env: AsteroidDodgerEnv) -> int: ...


def play(
    level: str, seed: int, policy: Controller | None, record: bool = False
) -> dict:
    count, speed = LEVELS[level]
    env = AsteroidDodgerEnv(
        **ARENA, num_asteroids=count, asteroid_speed=speed, seed=seed
    )
    return rollout(env, seed, policy, record)


def rollout(
    env: AsteroidDodgerEnv, seed: int, policy: Controller | None, record: bool = False
) -> dict:
    """Play one initialized layout, including any scripted asteroid spawns."""
    # Keep the random control independent of asteroid spawns.
    control = Random(f"control-{seed}")
    total = 0.0
    moves = 0
    frames = []

    def capture() -> None:
        frames.append([env.player_x, *[(a.x, a.y) for a in env.asteroids]])

    if record:
        capture()
    for tick in range(1, env.max_timesteps + 1):
        action = policy.act(env) if policy else control.choice(env.VALID_ACTIONS)
        moves += int(action != 0)
        _, reward, done, info = env.step(action)
        total += reward
        if record:
            capture()
        if done:
            result = dict(
                ticks=tick, reward=total, moves=moves, collision=info["collision"]
            )
            if record:
                result["frames"] = frames
            return result
    raise RuntimeError("Episode exceeded the time limit")


def summary(rows: list[dict]) -> dict:
    return {
        "clears": sum(not row["collision"] for row in rows),
        "episodes": len(rows),
        "reward": round(mean(row["reward"] for row in rows), 2),
        "ticks": round(mean(row["ticks"] for row in rows), 2),
        "moves": sum(row["moves"] for row in rows),
    }


def select(policies: list[Policy], seeds: range) -> list[dict]:
    ranking = []
    for policy in policies:
        rows = [play(level, seed, policy) for level in LEVELS for seed in seeds]
        ranking.append(dict(policy=asdict(policy), **summary(rows)))
    return sorted(ranking, key=lambda r: (-r["clears"], -r["reward"], r["moves"]))


def experiment(grid: Path, seed: int, size: int) -> dict:
    if not (0 <= seed <= 2**31 and 1 <= size <= 50):
        raise ValueError("Use seed 0..2147483648 and size 1..50")
    tuning = range(seed, seed + size)
    holdout = range(tuning.stop, tuning.stop + size)
    ranking = select(candidates(grid), tuning)
    winner = Policy(**ranking[0]["policy"])
    entrants = {"random": None, "baseline": BASELINE, "selected": winner}
    cases = [
        {
            "level": level,
            "seed": trial,
            "results": {
                name: play(level, trial, policy, record=name != "random")
                for name, policy in entrants.items()
            },
        }
        for level in LEVELS
        for trial in holdout
    ]
    scores = {
        name: summary([case["results"][name] for case in cases]) for name in entrants
    }
    return {
        "schema": 1,
        "arena": ARENA,
        "levels": LEVELS,
        "tuning": list(tuning),
        "holdout": list(holdout),
        "baseline": asdict(BASELINE),
        "ranking": ranking,
        "scores": scores,
        "cases": cases,
    }


def source_info(input_file: Path, *additional: Path) -> dict:
    paths = [Path(__file__), TEMPLATE, input_file, *additional]
    paths.extend(sorted((ROOT / "src/asteroid_game").rglob("*.py")))
    fingerprint = hashlib.sha256()
    for path in paths:
        fingerprint.update(hashlib.sha256(path.read_bytes()).digest())
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return dict(
        checkout_head=commit,
        inputs_sha256=fingerprint.hexdigest(),
        python=platform.python_version(),
        system=platform.system(),
    )


def new_run(parent: Path) -> Path:
    parent = parent.resolve()
    if parent.is_relative_to(ROOT):
        raise ValueError("Keep reports outside the checkout")
    parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="dodge-", dir=parent))


def save_review(data: dict, run: Path) -> None:
    payload = json.dumps(data, allow_nan=False, separators=(",", ":"))
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count("__RESULTS__") != 1:
        raise ValueError("Missing unique replay placeholder")
    page = template.replace("__RESULTS__", payload.replace("<", "\\u003c"))
    (run / "results.json").write_text(payload + "\n", encoding="utf-8")
    (run / "review.html").write_text(page, encoding="utf-8")


def write_report(data: dict, parent: Path) -> Path:
    run = new_run(parent)
    save_review(data, run)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701, help="First tuning seed")
    parser.add_argument("--size", type=int, default=12, help="Seeds per split (1-50)")
    parser.add_argument("--grid", type=Path, default=GRID)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    args = parser.parse_args()
    subprocess.run(
        [sys.executable, "-I", "-B", "-S", str(ROOT / "tests/test_dodge_lab.py")],
        cwd=ROOT,
        check=True,
    )
    data = experiment(args.grid, args.seed, args.size)
    data["source"] = source_info(args.grid)
    run = write_report(data, args.output)
    print("Selected", data["ranking"][0]["policy"])
    for name, score in data["scores"].items():
        print(name, score)
    print(run / "review.html")


if __name__ == "__main__":
    main()
