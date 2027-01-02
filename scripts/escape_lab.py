"""Train a guarded selector on historical Endurance decisions."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import adaptive_lab as a  # noqa: E402
from src.asteroid_game import escape  # noqa: E402

deep, memory, motion, lab = a.deep, a.memory, a.motion, a.lab
hardware = memory.hardware
STAGES = (*a.STAGES, 15360)
MODES = {"smoke": 12, "development": 100, "comparison": 500, "qualification": 2000}
MARGIN = 0.05


def options(lane, observation, profile):
    masks, risk, delta = observation[:3]
    base = memory.route(lane, masks)
    adaptive, scale = a.action(profile, lane, observation)
    scores = escape.exits(deep.targets(lane), masks, deep.ALL)
    urgent = escape.emergency(scores, base)
    moves = [base, adaptive, urgent]
    # All three experts must respect the longest known escape.
    for i, move in enumerate(moves):
        if scores[move].ticks < scores[urgent].ticks:
            moves[i] = urgent
    features = [lane / deep.LAST, scale]
    for move in moves:
        features.extend(
            [move == 1, move == 2, scores[move].ticks / 26, scores[move].room / 64]
        )
    for offset in (-12, -6, 0, 6, 12):
        x = max(0, min(deep.LAST, lane + offset))
        features.extend([float(risk[x]), float(delta[x])])
    return moves, features


def rescue(lane, observation):
    masks = observation[0]
    return escape.emergency(
        escape.exits(deep.targets(lane), masks, deep.ALL), memory.route(lane, masks)
    )


def selector(model, profile):
    @torch.inference_mode()
    def choose(lane, observation):
        moves, inputs = options(lane, observation, profile)
        if len(set(moves)) == 1:
            return moves[0]
        gains = model(torch.tensor(inputs, dtype=torch.float32))
        best = int(gains.argmax())
        return moves[best + 1] if gains[best] > MARGIN else moves[0]

    return choose


def actual(env):
    """Post-step ground truth for scoring only, independent of motion.forecast."""
    mask = 0
    for rock in env.asteroids:
        if (
            env.player_y
            < rock.y + env.asteroid_radius
            < env.player_y + env.player_height
        ):
            for lane in range(deep.LAST + 1):
                x = lane * deep.STEP
                if x < rock.x < x + env.player_width:
                    mask |= 1 << lane
    return mask


def diagnose(case):
    """Reconstruct first sightings by spawn, never passing them to the pilot."""
    env = motion.MotionArena("Endurance", case["seed"])
    paths = {
        k: [x // deep.STEP for x in r["positions"]] for k, r in case["results"].items()
    }
    seen = [None] * len(env.asteroids)
    blocked = []
    report = {}
    for t in range(max(map(len, paths.values())) - 1):
        before = []
        for i, r in enumerate(env.asteroids):
            before.append(r.y)
            if seen[i] is None and (r.x, r.y, r.vx, r.vy) in env.contacts:
                seen[i] = t
        env.step(0)
        blocked.append(actual(env))
        for i, r in enumerate(env.asteroids):
            if r.y < before[i]:
                seen[i] = None
        for key, path in paths.items():
            if t + 1 >= len(path):
                continue
            lane = path[t + 1]
            expected = t + 2 == len(path) and case["results"][key]["collision"]
            if bool(blocked[-1] & (1 << lane)) != expected:
                raise ValueError("Collision reconstruction mismatch")
            if expected:
                env.player_x = lane * deep.STEP
                warning = min(
                    t + 1 - (seen[i] if seen[i] is not None else t + 1)
                    for i, rock in enumerate(env.asteroids)
                    if env._collides_with_player(rock)
                )
                lead = escape.hindsight(path, blocked, deep.LAST)
                report[key] = dict(
                    warning=warning,
                    late=warning <= 8,
                    wall=min(lane, deep.LAST - lane) <= 2,
                    rescue_lead=lead,
                )
    return report


def replay(case, models, profile):
    """Rebuild the Safe routes stream and fork experts from identical states."""
    original = case["results"]["baseline"]
    env = motion.MotionArena("Endurance", case["seed"])
    ticks = original["ticks"]
    limit = min(a.STAGES[-1], ticks + 96)
    stream = a.Sensor(models)
    tape, blocked = [], []
    for t in range(limit):
        obs = stream.read(env.contacts, env.fog_left())
        tape.append(obs)
        move = memory.route(env.player_x // deep.STEP, obs[0]) if t < ticks else 0
        info = env.step(move)[3]
        blocked.append(actual(env))
        if t < ticks and (
            env.player_x != original["positions"][t + 1]
            or info["collision"] != (t + 1 == ticks and original["collision"])
        ):
            raise ValueError("Source trajectory changed")

    def rollout(start, lane, policy, end):
        for i in range(start, end):
            move = a.action(policy, lane, tape[i])[0]
            lane = deep.targets(lane)[move]
            if blocked[i] & (1 << lane):
                return i - start
        return end - start

    samples, records = [], []
    for depth in sorted({ticks, *(d for d in escape.WINDOWS if d < ticks)}):
        start = ticks - depth
        lane = original["positions"][start] // deep.STEP
        lengths = [rollout(start, lane, p, limit) for p in ("safe", profile, rescue)]
        records.append(dict(depth=depth, survived=lengths))
    # Extra near-impact examples. Use the same 96-step horizon for each expert.
    for start in range(max(0, ticks - 96), ticks, 3):
        lane = original["positions"][start] // deep.STEP
        moves, features = options(lane, tape[start], profile)
        if len(set(moves)) == 1:
            continue
        end = min(limit, start + 96)
        lengths = [rollout(start, lane, p, end) for p in ("safe", profile, rescue)]
        samples.append((features, [(v - lengths[0]) / 96 for v in lengths[1:]]))
    return dict(seed=case["seed"], forks=records, samples=samples)


def network():
    return nn.Sequential(nn.Linear(24, 64), nn.SiLU(), nn.Linear(64, 2))


def train(samples, seed, device):
    x, y = [torch.tensor(v, dtype=torch.float32, device=device) for v in zip(*samples)]
    torch.manual_seed(seed)
    model = network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    meter = hardware.TrainingMeter(model, device)
    for _ in range(100):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
    compute = meter.finish(model)
    return model.cpu().eval(), compute


def source_models(source):
    data = json.loads((source / "results.json").read_bytes())
    if data["schema"] != 9 or [c["seed"] for c in data["cases"]] != data["holdout"]:
        raise ValueError("Expected a complete adaptive run")
    checkpoints = [row["checkpoint"] for row in data["training"]]
    if len(checkpoints) != 2 or checkpoints[0]["sha256"] == checkpoints[1]["sha256"]:
        raise ValueError("Expected two different GRUs")
    models = []
    for i, cp in enumerate(checkpoints, 1):
        path = (source / f"risk-{i}.pth").resolve()
        if path.parent != source.resolve():
            raise ValueError("Checkpoint outside source")
        models.append(memory.restore(path, cp))
    tune = data["tuning"]
    return data, models, a.Profile(**tune["profiles"][tune["choice"]])


def cache(run, key, build):
    path = run / (key + ".json")
    if path.exists():
        record = json.loads(path.read_bytes())
        if sha256(record["payload"].encode()).hexdigest() != record["sha256"]:
            raise ValueError("Resume digest mismatch")
        return json.loads(record["payload"])
    value = build()
    payload = json.dumps(value, allow_nan=False, separators=(",", ":"))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(dict(payload=payload, sha256=sha256(payload.encode()).hexdigest())),
        encoding="utf-8",
    )
    tmp.replace(path)
    print(key, flush=True)
    return value


def advance(source, output, start, mode, request, resume=None):
    device = hardware.select_device(request)
    print("Selector training", hardware.describe(device), flush=True)
    data, models, profile = source_models(source)
    if not max(820001, data["seed"] + 200, max(data["holdout"]) + 1) <= start <= 2**31:
        raise ValueError("Use a fresh evaluation block")
    run = resume.resolve() if resume else lab.new_run(output)
    if run.is_relative_to(ROOT) or (resume and not (run / "config.json").is_file()):
        raise ValueError("Expected an external campaign directory")
    print("Run directory", run, flush=True)
    config = dict(
        mode=mode,
        seed=start,
        training=hardware.describe(device),
        source_sha256=sha256((source / "results.json").read_bytes()).hexdigest(),
        code=lab.source_info(
            Path(__file__),
            Path(a.__file__),
            Path(memory.__file__),
            Path(motion.__file__),
            Path(deep.__file__),
        ),
    )
    if cache(run, "config", lambda: config) != config:
        raise ValueError("Resume configuration changed")
    retries = [
        cache(run, f"replay-{case['seed']}", lambda: replay(case, models, profile))
        for case in data["cases"]
    ]
    samples = [pair for r in retries for pair in r["samples"]]
    if not samples:
        raise ValueError("No contrasting decisions")
    players = dict(baseline="safe", adaptive=profile, emergency=rescue)
    training = {}
    for i in range(3 if mode == "smoke" else 5):
        key = f"pilot-{i}"
        path = run / (key + ".pth")

        def fit():
            model, compute = train(samples, start + i, device)
            torch.save(model.state_dict(), path)
            return dict(
                seed=start + i, checkpoint=deep.replay.snapshot(path), compute=compute
            )

        record = cache(run, key, fit)
        if deep.replay.snapshot(path) != record["checkpoint"]:
            raise ValueError("Selector checkpoint mismatch")
        model = network()
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        players[key] = selector(model.eval(), profile)
        training[key] = record

    count = 12 if mode == "smoke" else 100
    validation = [
        cache(run, f"validate-{s}", lambda: a.fly(s, models, players, 1920))
        for s in range(start, start + count)
    ]
    ranking = {k: a.compare(validation, k, 1920) for k in players}
    winner = max(training, key=lambda k: (ranking[k]["clears"], ranking[k]["ticks"]))
    print("Validation", ranking, winner, flush=True)
    pilots = dict(
        baseline="safe",
        straight="straight",
        fixed="fixed",
        adaptive=profile,
        emergency=rescue,
        selected=players[winner],
    )
    holdout = list(range(start + 1000, start + 1000 + MODES[mode]))
    cases = []
    for seed in holdout:

        def flight():
            case = a.fly(seed, models, pilots, STAGES[-1], record=True)
            case["diagnosis"] = diagnose(case)
            return case

        cases.append(cache(run, f"test-{seed}", flight))
    stages = {str(n): {k: a.compare(cases, k, n) for k in pilots} for n in STAGES}
    delta = np.array(
        [
            c["results"]["selected"]["ticks"] - c["results"]["baseline"]["ticks"]
            for c in cases
        ]
    )
    rng = np.random.default_rng(start)
    means = [rng.choice(delta, size=len(delta)).mean() for _ in range(2000)]
    report = dict(
        schema=10,
        arena=data["arena"],
        fog=data["fog"],
        seed=start,
        config=config,
        training=training,
        choice=winner,
        validation=ranking,
        sample_count=len(samples),
        source_cases=len(retries),
        paired=dict(
            mean=float(delta.mean()),
            interval=np.percentile(means, [2.5, 97.5]).tolist(),
        ),
        holdout=holdout,
        cases=cases,
        stages=stages,
        source=config["code"],
        scores={k: lab.summary([c["results"][k] for c in cases]) for k in pilots},
    )
    lab.save_review(report, run)
    print("Paired change", report["paired"], "Stages", stages, flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=820001)
    parser.add_argument("--mode", choices=MODES, default="smoke")
    parser.add_argument("--device", choices=hardware.DEVICES, default="auto")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_escape_lab.py")],
        cwd=ROOT,
        check=True,
    )
    print(
        advance(
            args.source, args.output, args.seed, args.mode, args.device, args.resume
        )
        / "review.html"
    )


if __name__ == "__main__":
    main()
