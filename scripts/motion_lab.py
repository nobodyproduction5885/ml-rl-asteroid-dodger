"""Matched headless flights with individual velocities, occlusion and endurance."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import deep_flight as deep  # noqa: E402
from src.asteroid_game.env import Asteroid, AsteroidDodgerEnv  # noqa: E402

lab = deep.lab
LIMITS = {"Variable": 320, "Crosswind": 320, "Fog": 320, "Endurance": 960}
WIDTH = lab.ARENA["width"]
RADIUS = lab.ARENA["asteroid_radius"]
SIDE = WIDTH - 2 * RADIUS
FOG_WIDTH = 200
FOG_BOTTOM = 180


def reflected(x):
    """Fold an unbounded horizontal position back between the side walls."""
    return RADIUS + SIDE - abs((x - RADIUS) % (2 * SIDE) - SIDE)


@dataclass(slots=True)
class Rock(Asteroid):
    diagonal: bool
    vx: int = 0
    vy: int = 0

    def respawn(self, rng, width, height, radius):
        Asteroid.respawn(self, rng, width, height, radius)
        self.vy = rng.randint(7, 15)
        # Always draw both components so vertical motion stays matched.
        drift = rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
        self.vx = drift if self.diagonal else 0

    def descend(self, speed):
        self.y += self.vy
        self.x += self.vx
        if self.x < RADIUS or self.x > WIDTH - RADIUS:
            self.x = reflected(self.x)
            self.vx = -self.vx


class MotionArena(AsteroidDodgerEnv):
    def __init__(self, pattern, seed):
        self.pattern = pattern
        super().__init__(
            width=WIDTH,
            height=lab.ARENA["height"],
            asteroid_radius=RADIUS,
            num_asteroids=12,
            max_timesteps=LIMITS[pattern],
            seed=seed,
        )

    def _create_asteroid(self):
        rock = Rock(0, 0, self.pattern != "Variable")
        rock.respawn(self._rng, self.width, self.height, self.asteroid_radius)
        return rock

    def fog_left(self):
        if self.pattern not in ("Fog", "Endurance"):
            return None
        span = self.width - FOG_WIDTH
        return span - abs(self.timestep * 3 % (2 * span) - span)

    def _update_state_buffer(self):
        # Environment observations and the velocity sensor share one mask.
        left = self.fog_left()
        visible = []
        self._state_buffer.fill(-1)
        self._state_buffer[0] = self.player_x / self.width
        for i, rock in enumerate(self.asteroids):
            if rock.y < 0 or rock.y >= self.height:
                continue
            if (
                left is not None
                and left <= rock.x < left + FOG_WIDTH
                and rock.y < FOG_BOTTOM
            ):
                continue
            self._state_buffer[2 * i + 1] = rock.x / self.width
            self._state_buffer[2 * i + 2] = rock.y / self.height
            visible.append((rock.x, rock.y, rock.vx, rock.vy))
        self.contacts = tuple(visible)


def forecast(contacts, horizon=deep.HORIZON):
    """Project observed tracks only, ending at the last possible crossing."""
    masks = [0] * horizon
    top = lab.ARENA["height"] - 50
    for x, y, vx, vy in contacts:
        gap = top - y - RADIUS
        first = max(1, gap // vy + 1)
        last = min(horizon, (gap + 39) // vy)
        for t in range(first, last + 1):
            cx = reflected(x + t * vx)
            lo = max(0, (cx - 50) // deep.STEP + 1)
            hi = min(deep.LAST + 1, (cx - 1) // deep.STEP + 1)
            masks[t - 1] |= (1 << hi) - (1 << lo)
    return masks


def straight(lane, masks):
    """Original deterministic control with stable wait, left, right ties."""
    distances, hits = deep.rays(lane, masks)
    return min(range(3), key=lambda a: (-hits[a], distances[a]))


def neural(pilot):
    return lambda lane, masks: pilot.choose(deep.features(lane, masks))


def flight(pattern, seed, policy, *, samples=None, track=None):
    env = MotionArena(pattern, seed)
    # Stateful pilots start fresh and receive only the visible sensor stream.
    begin = getattr(policy, "begin_flight", None)
    observe = begin() if begin else None
    moves = 0
    total = 0
    positions = []

    def record():
        if track is None:
            return
        frame = [env.fog_left(), *((r.x, r.y) for r in env.asteroids)]
        if env.timestep == len(track):
            track.append(frame)
        elif frame != track[env.timestep]:
            raise ValueError("Paired layouts diverged")
        positions.append(env.player_x)

    record()
    while True:
        lane = env.player_x // deep.STEP
        if observe is None:
            masks = forecast(env.contacts)
            action = policy(lane, masks)
        else:
            action = observe(lane, env.contacts, env.fog_left())
        if samples is not None:
            if observe is not None:
                raise ValueError("Motion labels require a stateless policy")
            label = deep.teacher(lane, masks)
            if label is not None:
                samples.append((deep.features(lane, masks), label))
        moves += int(action != 0)
        _, reward, done, info = env.step(action)
        total += reward
        record()
        if done:
            result = dict(
                ticks=env.timestep,
                reward=total,
                moves=moves,
                collision=info["collision"],
            )
            if track is not None:
                result["positions"] = positions
            return result


def fit(run, start):
    samples = []
    records = []
    model = deep.network(start)

    def policy(lane, masks):
        return deep.teacher(lane, masks) or 0

    for generation in range(3):
        for pattern in ("Variable", "Crosswind", "Fog"):
            for s in range(start + 100 * generation, start + 100 * generation + 20):
                rows = []
                result = flight(pattern, s, policy, samples=rows)
                samples.extend(rows)
                if result["collision"]:
                    samples.extend(rows[-24:] * 4)
        deep.train(model, samples, start + generation)
        path = run / f"motion-{generation+1}.pth"
        torch.save(model.state_dict(), path)
        checkpoint = dict(**deep.replay.snapshot(path), kind="deadline")
        policy = neural(deep.restore(path, checkpoint))
        validation = {
            p: lab.summary(
                [flight(p, s, policy) for s in range(start + 300, start + 312)]
            )
            for p in LIMITS
        }
        records.append(
            dict(checkpoint=checkpoint, examples=len(samples), validation=validation)
        )
        print(path.name, {k: v["clears"] for k, v in validation.items()}, flush=True)
    return records


def rank(record):
    scores = record["validation"]
    return (
        sum(v["clears"] for v in scores.values()),
        sum(v["ticks"] / LIMITS[p] for p, v in scores.items()),
    )


def evaluate(players, holdout):
    cases = []
    by_pattern = {}
    for pattern in LIMITS:
        for seed in holdout:
            track = []
            results = {
                k: flight(pattern, seed, pilot, track=track)
                for k, pilot in players.items()
            }
            cases.append(dict(level=pattern, seed=seed, track=track, results=results))
        by_pattern[pattern] = {
            k: lab.summary([c["results"][k] for c in cases if c["level"] == pattern])
            for k in players
        }
        print(
            pattern,
            {k: v["clears"] for k, v in by_pattern[pattern].items()},
            flush=True,
        )
    scores = {k: lab.summary([c["results"][k] for c in cases]) for k in players}
    return dict(cases=cases, by_pattern=by_pattern, scores=scores)


def advance(source, parent, start=510001):
    path, digest, next_seed = deep.replay.load_source(source)
    if not max(510001, next_seed) <= start <= 2**31:
        raise ValueError("Use a fresh seed block after the source run")
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    original = run / "frozen.pth"
    shutil.copyfile(path, original)
    frozen = dict(file=original.name, sha256=digest, kind="deadline")
    champion = deep.restore(original, frozen)
    rounds = fit(run, start)
    candidate = max(rounds, key=rank)["checkpoint"]
    selected = deep.restore(run / candidate["file"], candidate)
    holdout = list(range(start + 500, start + 550))
    players = dict(
        baseline=straight, frozen=neural(champion), selected=neural(selected)
    )
    results = evaluate(players, holdout)
    data = dict(
        schema=7,
        arena=dict(width=WIDTH, height=lab.ARENA["height"], asteroid_radius=RADIUS),
        limits=LIMITS,
        fog=dict(width=FOG_WIDTH, bottom=FOG_BOTTOM),
        seed=start,
        rounds=rounds,
        candidate=candidate,
        frozen=frozen,
        holdout=holdout,
        source=dict(
            **lab.source_info(
                Path(__file__),
                Path(deep.__file__),
                Path(deep.replay.__file__),
                Path(deep.sc.__file__),
                Path(deep.dqn.__file__),
            ),
            torch=torch.__version__,
            numpy=deep.np.__version__,
        ),
        **results,
    )
    lab.save_review(data, run)
    print(candidate, results["scores"], flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=510001)
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_motion_lab.py")],
        cwd=ROOT,
        check=True,
    )
    print(advance(args.source, args.output, args.seed) / "review.html")


if __name__ == "__main__":
    main()
