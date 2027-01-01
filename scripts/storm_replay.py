"""Mine correctable failures, rehearse old skills and retain a local champion."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import dodge_lab as lab  # noqa: E402
from scripts import storm_curriculum as sc  # noqa: E402
from scripts import train_campaign as dqn  # noqa: E402
from src.asteroid_game.env import AsteroidDodgerEnv  # noqa: E402

PATTERNS = (*sc.PATTERNS, "Ambush")
TEACHER = lab.Policy(dqn.HORIZON, 0)
WINDOW = 24


def arena(pattern: str, seed: int, tier: int = 3) -> AsteroidDodgerEnv:
    if pattern != "Ambush":
        return sc.arena(pattern, seed)
    if tier not in range(1, 5):
        raise ValueError("Invalid difficulty")
    env = AsteroidDodgerEnv(
        **lab.ARENA, num_asteroids=sc.COUNT, asteroid_speed=8 + tier, seed=seed
    )
    rng = Random(f"ambush/{seed}")
    direction = rng.choice((-1, 1))
    center = env.player_x + env.player_width // 2 + rng.randint(-12, 12)
    # Target the starting lane and stagger threats on alternating flanks.
    # All positions are fixed before the first action, even during mining.
    for i in range(tier + 1):
        side = direction if i % 2 else -direction
        rock = env.asteroids[i]
        rock.x = center + side * ((i + 1) // 2) * rng.randint(33, 47)
        rock.y = -20 - i * (54 - 8 * tier) - rng.randint(0, 12)
    env._update_state_buffer()
    return env


def adjust(tier: int, clears: int, total: int) -> int:
    if not total:
        return tier
    if clears * 4 >= total * 3:
        return min(4, tier + 1)
    if clears * 4 <= total:
        return max(1, tier - 1)
    return tier


def load_source(source: Path) -> tuple[Path, str, int]:
    manifest = source / "champion.json"
    if manifest.exists():
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data["schema"] != 1:
            raise ValueError("Unknown champion format")
        chosen = data["winner"]
        start = data["next_seed"]
    else:
        data = json.loads((source / "results.json").read_text(encoding="utf-8"))
        if data["schema"] != 4:
            raise ValueError("Expected a curriculum or completed replay run")
        chosen = data["training"]["guided"]["chosen"]
        start = max(120001, max(data["holdout"]) + 1000)
    name = chosen["file"]
    if not re.fullmatch(r"[a-z0-9-]+\.pth", name):
        raise ValueError("Invalid checkpoint name")
    path = (source / name).resolve()
    if path.parent != source.resolve():
        raise ValueError("Checkpoint outside source")
    return path, chosen["sha256"], start


def snapshot(path: Path) -> dict:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(file=path.name, sha256=digest)


def trace(pattern, seed, pilot, tier=3):
    env = arena(pattern, seed, tier)
    history = []
    for _ in range(env.max_timesteps):
        state = dqn.sensors(env)
        action = pilot.act(env)
        history.append((state, action))
        _, _, done, info = env.step(action)
        if done:
            return history, bool(info["collision"])
    raise RuntimeError("Episode exceeded its budget")


def corrections(pattern, seed, tier, history):
    """Recreate the exact failed approach and label its last decisions."""
    env = arena(pattern, seed, tier)
    labels = []
    for i, (state, action) in enumerate(history):
        if i >= len(history) - WINDOW:
            if not np.array_equal(state, dqn.sensors(env)):
                raise ValueError("Replay diverged")
            # Once every next move hits, no action can repair that step.
            left, stop = sc.COUNT - 1, sc.COUNT + 2
            if min(state[left:stop]) < 1:
                labels.append((state, TEACHER.act(env)))
        _, _, done, info = env.step(action)
        if done:
            if not info["collision"] or i + 1 != len(history):
                raise ValueError("Unexpected replay termination")
            return labels
    raise ValueError("Expected a collision")


def mine(pilot, start, tier, failures, examples):
    logs = []
    for pattern in ("Storm", "Ambush"):
        for group in range(12):
            candidates = []
            for variant in range(1 if pattern == "Storm" else 3):
                seed = start + group * 3 + variant
                history, hit = trace(pattern, seed, pilot, tier)
                candidates.append((not hit, len(history), seed, history))
            # Prefer the earliest loss for which a full expert path exists.
            for clear, ticks, seed, history in sorted(candidates):
                expert, crashed = trace(pattern, seed, TEACHER, tier)
                if crashed:
                    continue
                examples.extend((s, a) for s, a in expert if s.max() > 0)
                labels = [] if clear else corrections(pattern, seed, tier, history)
                failures.extend(labels)
                logs.append(
                    dict(
                        pattern=pattern,
                        seed=seed,
                        clear=clear,
                        ticks=ticks,
                        labels=len(labels),
                        tier=tier if pattern == "Ambush" else None,
                    )
                )
                break
    return logs


def rehearse(pilot, start):
    records = []
    for pattern in ("Gates", "Slalom"):
        before = len(records)
        for seed in range(start, start + 6):
            history, hit = trace(pattern, seed, pilot)
            if not hit:
                records.extend(history)
        if len(records) == before:
            raise ValueError(f"No successful retention examples for {pattern}")
    return records


def fit(pilot, failures, examples, anchors, seed):
    """Fine-tune action preferences with mirrored corrections and rehearsal."""
    model = copy.deepcopy(pilot.model).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0008)
    rng = Random(seed)
    if not examples:
        raise ValueError("No solvable training layouts")
    for _ in range(180):
        batch = (
            rng.choices(examples, k=64)
            + rng.choices(failures or examples, k=32)
            + rng.choices(anchors, k=32)
        )
        states = torch.from_numpy(np.stack([s for s, _ in batch]))
        actions = torch.tensor([a for _, a in batch])
        inputs = torch.cat((states, states.flip(1)))
        targets = torch.cat((actions, torch.tensor([0, 2, 1])[actions]))
        loss = F.cross_entropy(model(inputs) / 0.08, targets)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite imitation loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return dqn.SensorPolicy(model)


def panel(policy, start, size):
    return {
        p: [lab.rollout(arena(p, s), s, policy) for s in range(start, start + size)]
        for p in sc.PATTERNS
    }


def qualifies(incumbent, challenger):
    for p in sc.PATTERNS:
        if not incumbent[p] or len(incumbent[p]) != len(challenger[p]):
            raise ValueError("Unmatched validation panels")
    for p in ("Gates", "Slalom"):
        if any(
            not a["collision"] and b["collision"]
            for a, b in zip(incumbent[p], challenger[p])
        ):
            return False
    old, new = (lab.summary(x["Storm"]) for x in (incumbent, challenger))
    return new["clears"] > old["clears"] and new["reward"] >= old["reward"]


def advance(source: Path, parent: Path, size: int = 24):
    if not 1 <= size <= 50:
        raise ValueError("Test size must be 1..50")
    path, digest, seed = load_source(source)
    if type(seed) is not int or not 0 <= seed <= 2**31:
        raise ValueError("Invalid seed allocation")
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    original = run / "incumbent.pth"
    shutil.copyfile(path, original)
    incumbent = dqn.restore(original, sc.WIDTH, digest)
    pilot = incumbent
    original_panel = panel(incumbent, seed + 500, 16)
    anchors = rehearse(incumbent, seed + 450)
    failures, examples, rounds = [], [], []
    tier = 2
    for index in range(4):
        start = seed + index * 100
        logs = mine(pilot, start, tier, failures, examples)
        pilot = fit(pilot, failures, examples, anchors, start)
        path = run / f"round-{index+1}.pth"
        torch.save(pilot.model.state_dict(), path)
        checkpoint = snapshot(path)
        pilot = dqn.restore(path, sc.WIDTH, checkpoint["sha256"])
        validation = panel(pilot, seed + 500, 16)
        stats = {k: lab.summary(v) for k, v in validation.items()}
        attempts = [x for x in logs if x["pattern"] == "Ambush"]
        rounds.append(
            dict(
                checkpoint=checkpoint,
                tier=tier,
                layouts=logs,
                corrections=len(failures),
                validation=stats,
                eligible=qualifies(original_panel, validation),
            )
        )
        print(
            path.name,
            tier,
            len(failures),
            {k: x["clears"] for k, x in stats.items()},
            flush=True,
        )
        tier = adjust(tier, sum(x["clear"] for x in attempts), len(attempts))

    selected = max(
        rounds,
        key=lambda r: (
            r["eligible"],
            r["validation"]["Storm"]["clears"],
            r["validation"]["Storm"]["reward"],
        ),
    )
    candidate = selected["checkpoint"]
    challenger = dqn.restore(run / candidate["file"], sc.WIDTH, candidate["sha256"])
    confirmation = {
        k: panel(p, seed + 600, 24)
        for k, p in (("baseline", incumbent), ("selected", challenger))
    }
    promoted = selected["eligible"] and qualifies(
        confirmation["baseline"], confirmation["selected"]
    )
    winner = candidate if promoted else snapshot(original)
    decision = dict(
        schema=1,
        winner=winner,
        previous=snapshot(original),
        promoted=promoted,
        next_seed=seed + 1000,
    )
    holdout = list(range(seed + 700, seed + 700 + size))
    players = {"baseline": incumbent, "selected": challenger, "planner": dqn.PLANNER}
    cases = [
        dict(
            level=p,
            seed=s,
            results={
                k: lab.rollout(arena(p, s), s, model, True)
                for k, model in players.items()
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
    data = dict(
        schema=5,
        arena=lab.ARENA,
        seed=seed,
        rounds=rounds,
        decision=decision,
        candidate=candidate,
        holdout=holdout,
        cases=cases,
        scores=scores,
        by_pattern=by_pattern,
        confirmation=confirmation,
        initial=original_panel,
        source=dict(
            **lab.source_info(Path(__file__), Path(sc.__file__), Path(dqn.__file__)),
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
    parser.add_argument("--size", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_storm_replay.py")],
        cwd=ROOT,
        check=True,
    )
    print(advance(args.source, args.output, args.size) / "review.html")


if __name__ == "__main__":
    main()
