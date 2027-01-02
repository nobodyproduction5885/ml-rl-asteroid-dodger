"""Learn where untracked rocks may arrive during long obscured flights."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import motion_lab as motion  # noqa: E402
from src.asteroid_game import training_device as hardware  # noqa: E402

lab, deep = motion.lab, motion.deep
LANES = deep.LAST + 1
FIRST, LAST = 6, 16
DESTINATION = 12


def project(contact):
    x, y, vx, vy = contact
    pos = motion.reflected(x + vx)
    return pos, y + vy, vx if pos == x + vx else -vx, vy


class Tracker:
    """Match by exact predicted kinematics, without simulator object IDs."""

    def __init__(self):
        self.tracks = set()

    def update(self, contacts, left):
        predicted = {project(c) for c in self.tracks}
        visible = set(contacts)
        hidden = set()
        if left is not None:
            hidden = {
                c
                for c in predicted
                if left <= c[0] < left + motion.FOG_WIDTH and c[1] < motion.FOG_BOTTOM
            }
        self.tracks = visible | hidden
        return visible - predicted, hidden


def inputs(left, visible, hidden, fresh):
    position = left / (motion.WIDTH - motion.FOG_WIDTH)
    return [
        position,
        len(visible) / 12,
        len(hidden) / 12,
        len(fresh) / 12,
        sum(y < motion.FOG_BOTTOM for _, y, _, _ in visible) / 12,
    ] + [max(0, 1 - abs(position * 8 - i)) for i in range(9)]


class Memory(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(14, 32, batch_first=True)
        self.head = nn.Linear(32, LANES)

    def forward(self, x, state=None):
        history, state = self.gru(x, state)
        return self.head(history), state


def expand(bits):
    return bits | (bits << 1) | (bits >> 1)


def route(lane, masks, risk=None):
    """Minimize exposure at tick 12 subject to a safe 26-tick path."""
    viable = deep.ALL
    for mask in reversed(masks[DESTINATION:]):
        viable = expand(viable) & (deep.ALL ^ mask)
    reach = 1 << lane
    for mask in masks[:DESTINATION]:
        reach = expand(reach) & (deep.ALL ^ mask)
    # Reach ends on tick 12. Viable starts on tick 13, one move later.
    options = reach & expand(viable)
    if not options:
        return motion.straight(lane, masks)

    # Prefer lanes with room to dodge an unexpected contact. The edge
    # beyond the last lane serves as a sentinel when the right side is clear.
    obstacles = 1 << LANES
    for mask in masks[:20]:
        obstacles |= mask

    def cost(x):
        left = (obstacles & ((1 << x) - 1)).bit_length()
        right = obstacles >> x
        clearance = min(x - left, (right & -right).bit_length() - 2, 6)
        exposure = 0 if risk is None else float(risk[x])
        wall = max(0, 9 - min(x, deep.LAST - x))
        return exposure + 0.012 * wall + 0.002 * abs(x - lane) - 0.018 * clearance

    choices = range(max(0, lane - DESTINATION), min(deep.LAST, lane + DESTINATION) + 1)
    target = min((x for x in choices if options & (1 << x)), key=cost)
    safe = 1 << target
    # The target already clears tick 12. Trace back through ticks 11..1.
    previous = DESTINATION - 1
    for mask in reversed(masks[:previous]):
        safe = expand(safe) & (deep.ALL ^ mask)
    return min(
        (i for i, x in enumerate(deep.targets(lane)) if safe & (1 << x)),
        key=lambda i: abs(deep.targets(lane)[i] - target),
    )


class Controller:
    def __init__(self, model=None, *, reset=False, straight=False, log=None):
        self.model, self.reset, self.straight, self.log = model, reset, straight, log

    def begin_flight(self):
        tracker = Tracker()
        state = None

        def choose(lane, visible, left):
            nonlocal state
            fresh, hidden = tracker.update(visible, left)
            masks = motion.forecast(tracker.tracks)
            if self.straight:
                return motion.straight(lane, masks)
            risk = None
            if left is not None:
                features = inputs(left, visible, hidden, fresh)
                if self.log is not None:
                    self.log.append((features, fresh))
                if self.model is not None:
                    with torch.inference_mode():
                        x = torch.tensor(features, dtype=torch.float32).view(1, 1, -1)
                        logits, state = self.model(x, None if self.reset else state)
                        risk = logits.sigmoid().flatten().numpy()
            return route(lane, masks, risk)

        return choose


def sequence(log):
    # Label earlier frames only after a new rock becomes visible. Its measured
    # velocity tells which lanes it will cross. No hidden scene data is read.
    targets = [0] * len(log)
    for now, (_, fresh) in enumerate(log):
        if not fresh:
            continue
        for dt, mask in enumerate(motion.forecast(fresh)[: LAST - 1], 1):
            if mask:
                hit = now + dt
                for t in range(max(0, hit - LAST), min(now, hit - FIRST + 1)):
                    targets[t] |= mask
    # Censor the tail where follow-up observations would be incomplete.
    n = max(0, len(log) - LAST)
    return (
        torch.tensor([row for row, _ in log[:n]], dtype=torch.float32),
        torch.tensor(
            [[(v >> i) & 1 for i in range(LANES)] for v in targets[:n]],
            dtype=torch.float32,
        ),
    )


def collect(start, count):
    rows = []
    for seed in range(start, start + count):
        log = []
        motion.flight("Endurance", seed, Controller(log=log))
        if len(log) > LAST:
            rows.append(sequence(log))
    return rows


def train(model, rows, optimizer):
    """Backpropagate in consecutive windows, carrying state only within a flight."""
    model.train()
    device = next(model.parameters()).device
    for begin in range(0, len(rows), 8):
        stop = begin + 8
        group = rows[begin:stop]
        lengths = torch.tensor([len(x) for x, _ in group], device=device)
        x, y = [
            nn.utils.rnn.pad_sequence(batch, batch_first=True).to(device)
            for batch in zip(*group)
        ]
        state = None
        for offset in range(0, x.size(1), 48):
            end = min(offset + 48, x.size(1))
            valid = torch.arange(offset, end, device=device)[None, :] < lengths[:, None]
            logits, state = model(x[:, offset:end], state)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[valid], y[:, offset:end][valid]
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite memory loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            state = state.detach()
    model.eval()


def restore(path, checkpoint):
    if deep.replay.snapshot(path)["sha256"] != checkpoint["sha256"]:
        raise ValueError("Memory checkpoint digest mismatch")
    model = Memory()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite memory weights")
    return model.eval()


def fit(run, start, device=torch.device("cpu")):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(start)
        model = Memory().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
    training = collect(start, 48)
    print("Training frames", sum(len(x) for x, _ in training), flush=True)
    records = []
    for epoch in range(1, 7):
        if epoch % 2:
            meter = hardware.TrainingMeter(model, device)
        train(model, training, optimizer)
        if epoch % 2:
            continue
        compute = meter.finish(model)
        print("Two training epochs", compute, flush=True)
        path = run / f"memory-{epoch}.pth"
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, path)
        cp = deep.replay.snapshot(path)
        pilot = Controller(restore(path, cp))
        summary = lab.summary(
            [
                motion.flight("Endurance", s, pilot)
                for s in range(start + 100, start + 112)
            ]
        )
        records.append(
            dict(epoch=epoch, checkpoint=cp, validation=summary, compute=compute)
        )
        print(path.name, summary, flush=True)
    return records


@torch.inference_mode()
def calibration(model, rows):
    count = 0
    error = reset_error = positives = 0.0
    for x, y in rows:
        full, _ = model(x.unsqueeze(0))
        reset, _ = model(x.unsqueeze(1))
        error += (full[0].sigmoid() - y).square().sum().item()
        reset_error += (reset[:, 0].sigmoid() - y).square().sum().item()
        positives += y.sum().item()
        count += y.numel()
    return dict(
        lane_ticks=count,
        prevalence=positives / count,
        brier=error / count,
        reset_brier=reset_error / count,
    )


def advance(source, parent, start=610001, device="auto"):
    target = hardware.select_device(device)
    print("Memory training", hardware.describe(target), flush=True)
    path, digest, next_seed = deep.replay.load_source(source)
    if not max(610001, next_seed) <= start <= 2**31:
        raise ValueError("Use a fresh seed block after the source run")
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    original = run / "frozen.pth"
    shutil.copyfile(path, original)
    frozen = dict(file=original.name, sha256=digest, kind="deadline")
    champion = deep.restore(original, frozen)
    rounds = fit(run, start, target)
    best = max(
        rounds, key=lambda r: (r["validation"]["clears"], r["validation"]["ticks"])
    )
    candidate = best["checkpoint"]
    model = restore(run / candidate["file"], candidate)
    holdout = list(range(start + 500, start + 550))
    players = dict(
        baseline=motion.straight,
        frozen=motion.neural(champion),
        tracked=Controller(straight=True),
        route=Controller(),
        reset=Controller(model, reset=True),
        selected=Controller(model),
    )
    results = motion.evaluate(players, holdout)
    metrics = calibration(model, collect(start + 500, len(holdout)))
    data = dict(
        schema=8,
        arena=dict(
            width=motion.WIDTH,
            height=lab.ARENA["height"],
            asteroid_radius=motion.RADIUS,
        ),
        limits=motion.LIMITS,
        fog=dict(width=motion.FOG_WIDTH, bottom=motion.FOG_BOTTOM),
        seed=start,
        rounds=rounds,
        candidate=candidate,
        frozen=frozen,
        holdout=holdout,
        calibration=metrics,
        source=dict(
            **lab.source_info(
                Path(__file__),
                Path(motion.__file__),
                Path(deep.__file__),
                Path(deep.replay.__file__),
                Path(deep.sc.__file__),
                Path(deep.dqn.__file__),
            ),
            torch=torch.__version__,
            numpy=np.__version__,
        ),
        **results,
    )
    lab.save_review(data, run)
    print(candidate, metrics, flush=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=610001)
    parser.add_argument("--device", choices=hardware.DEVICES, default="auto")
    args = parser.parse_args()
    torch.set_num_threads(1)
    subprocess.run(
        [sys.executable, "-I", "-B", str(ROOT / "tests/test_memory_lab.py")],
        cwd=ROOT,
        check=True,
    )
    print(advance(args.source, args.output, args.seed, args.device) / "review.html")


if __name__ == "__main__":
    main()
