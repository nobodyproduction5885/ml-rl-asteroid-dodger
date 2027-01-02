"""Replay prior crashes, tune risk influence and extend masked survival tests."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import memory_lab as memory  # noqa: E402

lab, motion, deep = memory.lab, memory.motion, memory.deep
WINDOW = 48
STAGES = (960, 1920, 3840, 7680)


@dataclass(frozen=True)
class Profile:
    gain: float
    cap: float


PROFILES = [Profile(g, c) for c in (0.012, 0.026, 0.052) for g in (0.2, 0.5, 1.0)]


class Sensor:
    """The pilots share a sensor stream. No ship action changes rock motion."""

    def __init__(self, models):
        self.tracker = memory.Tracker()
        self.models = models
        self.states = [None] * len(models)

    @torch.inference_mode()
    def read(self, contacts, left):
        fresh, hidden = self.tracker.update(contacts, left)
        masks = motion.forecast(self.tracker.tracks)
        x = torch.tensor(
            memory.inputs(left, contacts, hidden, fresh), dtype=torch.float32
        ).view(1, 1, -1)
        risks = []
        for i, model in enumerate(self.models):
            logits, self.states[i] = model(x, self.states[i])
            risks.append(logits.sigmoid().flatten().numpy())
        a, b = risks
        return masks, (a + b) * 0.5, np.abs(a - b)


def weight(profile, lane, masks, risk, disagreement):
    """Favor clear signals on open routes. Cap the largest possible cost change."""
    radius = memory.DESTINATION
    lo = max(0, lane - radius)
    hi = min(memory.LANES, lane + radius + 1)
    local = risk[lo:hi]
    spread = float(local.max() - local.min())
    if spread <= 0.01:
        return 0.0
    # Count the reachable positions after six ticks of known hazards.
    reach = 1 << lane
    for mask in masks[:6]:
        reach = memory.expand(reach) & (deep.ALL ^ mask)
    space = reach.bit_count() / 13
    confidence = spread / (spread + 0.04 + 2 * float(disagreement[lo:hi].mean()))
    return min(profile.gain * confidence, profile.cap / spread) * space


def action(policy, lane, observation):
    if callable(policy):
        return policy(lane, observation), 0.0
    masks, risk, disagreement = observation[:3]
    if policy == "safe":
        return memory.route(lane, masks), 0.0
    if policy == "straight":
        return motion.straight(lane, observation[3]), 0.0
    scale = (
        1.0 if policy == "fixed" else weight(policy, lane, masks, risk, disagreement)
    )
    return memory.route(lane, masks, risk * scale), scale


def load_sources(sources, run):
    models, history, provenance = [], {}, []
    for i, source in enumerate(sources):
        data = json.loads((source / "results.json").read_bytes())
        if data["schema"] != 8:
            raise ValueError("Expected completed memory runs")
        cp = data["candidate"]
        if cp["file"] not in ("memory-2.pth", "memory-4.pth", "memory-6.pth"):
            raise ValueError("Unknown memory checkpoint")
        path = (source / cp["file"]).resolve()
        if path.parent != source.resolve():
            raise ValueError("Checkpoint outside source")
        dest = run / f"risk-{i+1}.pth"
        shutil.copyfile(path, dest)
        models.append(memory.restore(dest, cp))
        provenance.append(
            dict(seed=data["seed"], checkpoint=deep.replay.snapshot(dest))
        )
        for case in data["cases"]:
            if case["level"] != "Endurance":
                continue
            seed = case["seed"]
            if seed in history:
                raise ValueError("Repeated source layout")
            history[seed] = case["results"]["route"]
    if (
        len(models) != 2
        or len(history) != 100
        or len({p["checkpoint"]["sha256"] for p in provenance}) != 2
    ):
        raise ValueError("Use two distinct memory runs with 50 Endurance cases each")
    return models, history, provenance


def frame(env):
    return [env.fog_left(), *((r.x, r.y) for r in env.asteroids)]


def spawns(env):
    return [
        [env.timestep, i, r.x, r.y, r.vx, r.vy] for i, r in enumerate(env.asteroids)
    ]


def fly(seed, models, policies, limit, *, original=None, record=False):
    """Fork only after rebuilding the planner prefix and both GRU states."""
    env = motion.MotionArena("Endurance", seed)
    env.max_timesteps = limit
    stream = Sensor(models)
    observers = {
        k: p.begin_flight() for k, p in policies.items() if hasattr(p, "begin_flight")
    }
    start = max(0, original["ticks"] - WINDOW) if original else 0
    prefix = [env.player_x]
    moves = 0
    for _ in range(start):
        masks, _, _ = stream.read(env.contacts, env.fog_left())
        for observe in observers.values():
            observe(env.player_x // deep.STEP, env.contacts, env.fog_left())
        move = memory.route(env.player_x // deep.STEP, masks)
        moves += int(move != 0)
        if env.step(move)[2]:
            raise ValueError("Early replay termination")
        prefix.append(env.player_x)
    if original and prefix != original["positions"][: start + 1]:
        raise ValueError("Replay prefix mismatch")
    live = {k: copy.deepcopy(env) for k in policies}
    positions = {k: prefix.copy() for k in policies}
    movements = dict.fromkeys(policies, moves)
    totals = dict.fromkeys(policies, 0.0)
    results = {}
    events = spawns(env) if record else []
    previous = frame(env)
    while live:
        ref = next(iter(live.values()))
        contacts, left = ref.contacts, ref.fog_left()
        observation = (*stream.read(contacts, left), motion.forecast(contacts))
        scene = None
        for key, world in list(live.items()):
            if world.contacts != contacts or world.fog_left() != left:
                raise ValueError("Mismatched observation streams")
            lane = world.player_x // deep.STEP
            if key in observers:
                move, scale = observers[key](lane, contacts, left), 0.0
            else:
                move, scale = action(policies[key], lane, observation)
            totals[key] += scale
            movements[key] += int(move != 0)
            _, _, done, info = world.step(move)
            if record or original:
                positions[key].append(world.player_x)
            if record:
                current = frame(world)
                if scene is None:
                    scene = current
                    for i, r in enumerate(world.asteroids):
                        if r.y < previous[i + 1][1]:
                            events.append([world.timestep, i, r.x, r.y, r.vx, r.vy])
                    previous = scene
                elif current != scene:
                    raise ValueError("World trajectories diverged")
            if done:
                hit = bool(info["collision"])
                ticks = world.timestep
                result = dict(
                    ticks=ticks,
                    reward=ticks - 101 * hit,
                    moves=movements[key],
                    collision=hit,
                    mean_weight=round(totals[key] / (ticks - start), 6),
                )
                if record:
                    result["positions"] = positions[key]
                results[key] = result
                del live[key]
    if original:
        for field in ("ticks", "reward", "collision", "moves"):
            if results["baseline"][field] != original[field]:
                raise ValueError("Planner outcome changed")
        if positions["baseline"] != original["positions"]:
            raise ValueError("Planner trajectory changed")
    return dict(
        level="Endurance", seed=seed, start=start, results=results, events=events
    )


def cleared(result, limit):
    return result["ticks"] > limit or (
        result["ticks"] == limit and not result["collision"]
    )


def compare(cases, key, limit):
    saved = lost = clears = ticks = 0
    for c in cases:
        base = cleared(c["results"]["baseline"], limit)
        r = c["results"][key]
        win = cleared(r, limit)
        clears += win
        saved += win and not base
        lost += base and not win
        ticks += min(r["ticks"], limit)
    return dict(
        episodes=len(cases),
        clears=clears,
        saved=saved,
        lost=lost,
        ticks=round(ticks / len(cases), 2),
    )


def tune(models, history, start):
    grid = {f"p{i}": p for i, p in enumerate(PROFILES)}
    policies = dict(baseline="safe", **grid)
    retries = [fly(s, models, policies, 960, original=r) for s, r in history.items()]
    ranking = {k: compare(retries, k, 960) for k in policies}

    # Regressions cost twice as much as rescues in targeted replay.
    def score(k):
        r = ranking[k]
        return r["saved"] - 2 * r["lost"], r["ticks"]

    finalists = sorted(grid, key=score, reverse=True)[:3]
    print("Replay", ranking, flush=True)
    shortlist = dict(baseline="safe", **{k: grid[k] for k in finalists})
    validation = [fly(s, models, shortlist, 1920) for s in range(start, start + 24)]
    checks = {k: [compare(validation, k, n) for n in STAGES[:2]] for k in shortlist}

    def rank(k):
        a, b = checks[k]
        return a["clears"] + b["clears"], b["ticks"], score(k)

    choice = max(finalists, key=rank)
    print("Validation", choice, checks, flush=True)
    return (
        dict(
            profiles={k: asdict(p) for k, p in grid.items()},
            replay=ranking,
            retries=retries,
            validation=checks,
            choice=choice,
        ),
        grid[choice],
    )


def advance(sources, parent, start=710001, size=50):
    if type(start) is not int or not 710001 <= start <= 2**31 or not 1 <= size <= 100:
        raise ValueError("Expected seed 710001..2147483648 and 1..100 test seeds")
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    models, history, provenance = load_sources(sources, run)
    if start <= max(history):
        raise ValueError("Use fresh seeds after both source runs")
    tuning, selected = tune(models, history, start)
    holdout = list(range(start + 100, start + 100 + size))
    policies = dict(
        baseline="safe", straight="straight", fixed="fixed", selected=selected
    )
    cases = []
    for i, s in enumerate(holdout, 1):
        cases.append(fly(s, models, policies, STAGES[-1], record=True))
        if i % 10 == 0:
            print("Test flights per pilot", i, flush=True)
    scores = {k: lab.summary([c["results"][k] for c in cases]) for k in policies}
    stages = {str(n): {k: compare(cases, k, n) for k in policies} for n in STAGES}
    data = dict(
        schema=9,
        arena=dict(
            width=motion.WIDTH,
            height=lab.ARENA["height"],
            asteroid_radius=motion.RADIUS,
        ),
        fog=dict(width=motion.FOG_WIDTH, bottom=motion.FOG_BOTTOM),
        seed=start,
        training=provenance,
        tuning=tuning,
        holdout=holdout,
        cases=cases,
        scores=scores,
        stages=stages,
        source=dict(
            **lab.source_info(
                Path(__file__),
                Path(memory.__file__),
                Path(motion.__file__),
                Path(deep.__file__),
                Path(deep.replay.__file__),
                Path(deep.sc.__file__),
                Path(deep.dqn.__file__),
            ),
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    lab.save_review(data, run)
    print("Stages", stages, flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs=2, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=710001)
    parser.add_argument("--size", type=int, default=50)
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_adaptive_lab.py")],
        cwd=ROOT,
        check=True,
    )
    print(advance(args.sources, args.output, args.seed, args.size) / "review.html")


if __name__ == "__main__":
    main()
