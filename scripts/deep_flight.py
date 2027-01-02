"""Learn collision deadlines from visible rocks and compare independent pilots."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import storm_replay as replay  # noqa: E402

lab, sc, dqn = replay.lab, replay.sc, replay.dqn
PATTERNS = (*replay.PATTERNS, "Barrage")
HORIZON = 26
STEP = 5
LAST = (lab.ARENA["width"] - 50) // STEP
ALL = (1 << (LAST + 1)) - 1


class Barrage(sc.WaveArena):
    """Fast alternating slots. The two flanks can arrive a tick apart."""

    def __init__(self, seed):
        rng = Random(f"barrage/{seed}")
        sign = rng.choice([-1, 1])
        self.early_side = rng.choice([0, 1])
        self.waves = []
        for _ in range(16):
            center = 220 + sign * rng.choice([35, 40, 45])
            half = rng.choice([28, 30, 32])
            left, right = center - half, center + half
            self.waves.append(
                [12 + (left - 12) * i // 5 for i in range(6)]
                + [right + (428 - right) * i // 5 for i in range(6)]
            )
            sign *= -1
        replay.AsteroidDodgerEnv.__init__(
            self, **lab.ARENA, num_asteroids=12, asteroid_speed=14, seed=seed
        )

    def _create_asteroid(self):
        rock = super()._create_asteroid()
        # All columns share the same respawn period. Offset one half by one
        # step at launch so the phase difference persists through respawns.
        if (rock.x >= self.waves[0][6]) == self.early_side:
            rock.y += self.asteroid_speed
        return rock


def arena(pattern, seed):
    return Barrage(seed) if pattern == "Barrage" else replay.arena(pattern, seed)


def forecast(env):
    """Bit i marks a collision at ship x = 5*i. Index zero is the next tick."""
    n = min(HORIZON, env.max_timesteps - env.timestep)
    blocked = [0] * n
    speed = env.asteroid_speed
    for rock in env.asteroids:
        if rock.y < 0:
            continue
        gap = env.player_y - rock.y - env.asteroid_radius
        first = max(0, gap // speed)
        stop = min(n, (gap + env.player_height - 1) // speed)
        if first >= stop:
            continue
        start = max(0, (rock.x - env.player_width) // STEP + 1)
        end = min(LAST + 1, (rock.x - 1) // STEP + 1)
        mask = (1 << end) - (1 << start)
        for t in range(first, stop):
            blocked[t] |= mask
    return blocked


def targets(lane):
    return lane, max(0, lane - 1), min(LAST, lane + 1)


def teacher(lane, blocked):
    """Backward reachability over visible threats. Used only to label data."""
    viable = ALL
    for mask in reversed(blocked):
        viable = (viable | viable << 1 | viable >> 1) & (ALL ^ mask)
    order = [0, 1, 2]
    distances, hits = rays(lane, blocked)
    if hits[0] < HORIZON:
        order.sort(key=lambda a: (-hits[a], distances[a]))
    for action in order:
        x = targets(lane)[action]
        if viable & (1 << x):
            return action
    return None


def rays(lane, blocked):
    """Measure exposure when stationary or drifting to the nearest open lane."""
    occupied = 0
    for mask in blocked:
        occupied |= mask
    free = ALL ^ occupied
    left = (free & ((1 << (lane + 1)) - 1)).bit_length() - 1
    right = free >> lane
    dl = lane - left if left >= 0 else LAST + 1
    dr = (right & -right).bit_length() - 1 if right else LAST + 1
    distances = [0, dl, dr]
    hits = [HORIZON] * 3
    x, y = lane, lane
    for t, mask in enumerate(blocked):
        if t < dl and x:
            x -= 1
        if t < dr and y < LAST:
            y += 1
        if mask:
            for i, pos in enumerate((lane, x, y)):
                if mask & (1 << pos):
                    hits[i] = min(t, hits[i])
    return distances, hits


def features(lane, blocked):
    # Evaluate each time slice independently. No search over sequences of moves.
    # At t ticks after the next action there are t more steps to leave danger.
    positions = targets(lane)
    slack = [8, 8, 8]
    hit = [HORIZON] * 3
    previous = 0
    for t, mask in enumerate(blocked):
        new = mask & ~previous
        previous = mask
        if not new:
            continue
        free = ALL ^ mask
        for i, x in enumerate(positions):
            bit = 1 << x
            if mask & bit:
                hit[i] = min(hit[i], t)
                left = (free & (bit - 1)).bit_length()
                right = free >> x
                dl = x + 1 - left if left else LAST + 1
                dr = (right & -right).bit_length() - 1 if right else LAST + 1
                slack[i] = min(slack[i], t - min(dl, dr))
    distances, strikes = rays(lane, blocked)
    return (
        [v / 8 for v in slack]
        + [float(v < 0) for v in slack]
        + [v / HORIZON for v in hit]
        + [min(v, 27) / 27 for v in distances]
        + [v / HORIZON for v in strikes]
        + [float(v == HORIZON) for v in strikes]
    )


def network(seed):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return nn.Sequential(nn.Linear(18, 32), nn.ReLU(), nn.Linear(32, 3))


class Pilot:
    def __init__(self, model):
        self.weights = [v.detach().numpy().copy() for v in model.parameters()]

    def choose(self, state):
        w, b, out, bias = self.weights
        hidden = np.maximum(w @ np.asarray(state, dtype=np.float32) + b, 0)
        return int(np.argmax(out @ hidden + bias))

    def act(self, env):
        return self.choose(features(env.player_x // STEP, forecast(env)))


def collect(pattern, seed, pilot=None):
    env = arena(pattern, seed)
    samples = []
    for _ in range(env.max_timesteps):
        lane = env.player_x // STEP
        blocked = forecast(env)
        label = teacher(lane, blocked)
        state = features(lane, blocked)
        if label is not None:
            samples.append((state, label))
        action = pilot.choose(state) if pilot else (label or 0)
        _, _, done, info = env.step(action)
        if done:
            return bool(info["collision"]), env.timestep, samples
    raise RuntimeError("No terminal step")


def train(model, samples, seed):
    # Balance urgent escapes against the far more common safe waits.
    wait = [s for s, a in samples if not a]
    move = [(s, a) for s, a in samples if a]
    rng = Random(seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.012)
    for _ in range(250):
        batch = [(x, 0) for x in rng.choices(wait, k=96)] + rng.choices(move, k=96)
        x = torch.tensor([s for s, _ in batch], dtype=torch.float32)
        y = torch.tensor([a for _, a in batch])
        mirror = x.reshape(-1, 6, 3)[:, :, [0, 2, 1]].reshape(-1, 18)
        states = torch.cat((x, mirror))
        labels = torch.cat((y, torch.tensor([0, 2, 1])[y]))
        loss = nn.functional.cross_entropy(model(states), labels)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()


def mine(pilot, start, samples):
    """Aggregate teacher labels on states visited by this particular network."""
    attacks = []
    for pattern in ("Storm", "Ambush", "Barrage"):
        for group in range(4):
            trials = []
            for i in range(3):
                seed = start + 3 * group + i
                hit, ticks, rows = collect(pattern, seed, pilot)
                errors = sum(pilot.choose(s) != a for s, a in rows)
                trials.append((not hit, ticks, -errors, seed, rows))
            for clear, ticks, errors, seed, rows in sorted(trials):
                crashed, _, expert = collect(pattern, seed)
                if crashed:
                    continue
                samples.extend(expert)
                samples.extend(rows)
                if not clear:
                    samples.extend(rows[-24:] * 8)
                attacks.append(
                    dict(
                        pattern=pattern,
                        seed=seed,
                        ticks=ticks,
                        clear=clear,
                        disagreements=-errors,
                    )
                )
                break
    return attacks


def restore(path, checkpoint):
    if checkpoint["kind"] == "guided":
        return dqn.restore(path, sc.WIDTH, checkpoint["sha256"])
    if (
        checkpoint["kind"] != "deadline"
        or replay.snapshot(path)["sha256"] != checkpoint["sha256"]
    ):
        raise ValueError("Invalid checkpoint or digest")
    model = network(0)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite weights")
    return Pilot(model)


def panel(pilot, seeds):
    return {p: [lab.rollout(arena(p, s), s, pilot) for s in seeds] for p in PATTERNS}


def qualifies(previous, current):
    if not replay.qualifies(previous, current):
        return False
    for p in ("Ambush", "Barrage"):
        if not previous[p] or len(previous[p]) != len(current[p]):
            raise ValueError("Unmatched attack panels")
        if lab.summary(current[p])["clears"] < lab.summary(previous[p])["clears"]:
            return False
    return True


def rank(record):
    v = record["validation"]
    return (
        record["eligible"],
        sum(v[p]["clears"] for p in PATTERNS),
        v["Storm"]["clears"],
        sum(v[p]["reward"] for p in PATTERNS),
    )


def lineage(run, seed, examples, previous, validation):
    model = network(seed)
    samples = examples.copy()
    records = []
    pilot = None
    for g in range(3):
        attacks = mine(pilot, seed + g * 100, samples) if pilot else []
        train(model, samples, seed + g)
        path = run / f"pilot-{seed}-{g+1}.pth"
        torch.save(model.state_dict(), path)
        checkpoint = dict(**replay.snapshot(path), kind="deadline")
        pilot = restore(path, checkpoint)
        flights = panel(pilot, validation)
        scores = {p: lab.summary(rows) for p, rows in flights.items()}
        records.append(
            dict(
                seed=seed,
                generation=g + 1,
                checkpoint=checkpoint,
                samples=len(samples),
                attacks=attacks,
                validation=scores,
                eligible=qualifies(previous, flights),
            )
        )
        print(path.name, {p: v["clears"] for p, v in scores.items()}, flush=True)
    return records


def advance(source, parent):
    manifest = json.loads((source / "champion.json").read_bytes())
    path, digest, start = replay.load_source(source)
    if type(start) is not int or not 0 <= start <= 2**31:
        raise ValueError("Invalid seed allocation")
    start = max(400001, start)
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    original = run / "incumbent.pth"
    shutil.copyfile(path, original)
    previous = dict(
        file=original.name, sha256=digest, kind=manifest["winner"].get("kind", "guided")
    )
    baseline = restore(original, previous)
    validation = list(range(start + 400, start + 416))
    confirm = list(range(start + 500, start + 524))
    initial = panel(baseline, validation)
    examples = []
    for p in PATTERNS:
        for s in range(start, start + 16):
            crashed, _, rows = collect(p, s)
            if not crashed:
                examples.extend(rows)
    groups = [
        lineage(run, start + offset, examples, initial, validation)
        for offset in (20, 40, 60)
    ]
    finalists = [max(group, key=rank) for group in groups]
    candidate = max(finalists, key=rank)["checkpoint"]
    selected = restore(run / candidate["file"], candidate)
    confirmation = {
        "baseline": panel(baseline, confirm),
        "selected": panel(selected, confirm),
    }
    promoted = max(finalists, key=rank)["eligible"] and qualifies(
        confirmation["baseline"], confirmation["selected"]
    )
    decision = dict(
        schema=1,
        winner=candidate if promoted else previous,
        previous=previous,
        promoted=promoted,
        next_seed=start + 1000,
    )
    holdout = list(range(start + 700, start + 750))
    players = dict(baseline=baseline, selected=selected, planner=dqn.PLANNER)
    cases = [
        dict(
            level=p,
            seed=s,
            results={
                k: lab.rollout(arena(p, s), s, v, True) for k, v in players.items()
            },
        )
        for p in PATTERNS
        for s in holdout
    ]
    scores = {k: lab.summary([c["results"][k] for c in cases]) for k in players}
    by_pattern = {
        p: {
            k: lab.summary([c["results"][k] for c in cases if c["level"] == p])
            for k in players
        }
        for p in PATTERNS
    }
    for record in finalists:
        cp = record["checkpoint"]
        if cp == candidate:
            record["test"] = {p: by_pattern[p]["selected"] for p in PATTERNS}
        else:
            pilot = restore(run / cp["file"], cp)
            record["test"] = {
                p: lab.summary(v) for p, v in panel(pilot, holdout).items()
            }
    data = dict(
        schema=6,
        arena=lab.ARENA,
        seed=start,
        rounds=sum(groups, []),
        initial=initial,
        validation=validation,
        confirm=confirm,
        confirmation=confirmation,
        decision=decision,
        candidate=candidate,
        holdout=holdout,
        cases=cases,
        scores=scores,
        by_pattern=by_pattern,
        source=dict(
            **lab.source_info(
                Path(__file__),
                Path(replay.__file__),
                Path(sc.__file__),
                Path(dqn.__file__),
            ),
            torch=torch.__version__,
            numpy=np.__version__,
        ),
    )
    lab.save_review(data, run)
    pending = run / "champion.tmp"
    pending.write_text(json.dumps(decision, indent=2), encoding="utf-8")
    pending.replace(run / "champion.json")
    print(decision, scores, flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_deep_flight.py")],
        cwd=ROOT,
        check=True,
    )
    print(advance(args.source, args.output) / "review.html")


if __name__ == "__main__":
    main()
