"""Learn per-lane uncertainty from future first sightings, without scene IDs."""

import torch
from torch import nn

from scripts import memory_lab as memory

LANES = memory.LANES
DURATION = 32


class Forecast(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(14, 64, batch_first=True)
        self.head = nn.Sequential(nn.Linear(64, 96), nn.SiLU(), nn.Linear(96, LANES))

    def forward(self, x, state=None):
        history, state = self.gru(x, state)
        return self.head(history), state


def observations(seed, steps):
    # The sensor is independent of the ship. Follow the same background
    # after a hit, retaining exactly 16 extra frames for delayed labels.
    env = memory.motion.MotionArena("Endurance", seed)
    tracker = memory.Tracker()
    log = []
    for _ in range(steps + memory.LAST):
        left = env.fog_left()
        fresh, hidden = tracker.update(env.contacts, left)
        log.append((memory.inputs(left, env.contacts, hidden, fresh), fresh))
        env.step(0)
    return memory.sequence(log)


def dataset(first, count, device, steps=512):
    pairs = [observations(s, steps) for s in range(first, first + count)]
    return tuple(torch.stack(batch).to(device) for batch in zip(*pairs))


def mirror(x):
    # Reverse the moving window and its nine spatial basis functions.
    return torch.cat((1 - x[..., :1], x[..., 1:5], x[..., 5:].flip(-1)), dim=-1)


def train(first, device, count=256, epochs=32):
    x, y = dataset(first, count, device)
    torch.manual_seed(first)
    model = Forecast().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    meter = memory.hardware.TrainingMeter(model, device)
    for epoch in range(epochs):
        if epoch == epochs * 3 // 4:
            optimizer.param_groups[0]["lr"] *= 0.25
        for idx in torch.randperm(count, device=device).split(16):
            inputs, labels = x[idx], y[idx]
            if epoch % 2:
                inputs, labels = mirror(inputs), labels.flip(-1)
            logits, _ = model(inputs)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
    return model.eval(), {
        "first": first,
        "layouts": count,
        "epochs": epochs,
        "frames": count * x.size(1),
        "compute": meter.finish(model),
    }


def sustained(x):
    """Lane centers continuously covered by the moving upper mask."""
    left = (240 * x[..., :1]).round()
    centers = 5 * torch.arange(LANES, device=x.device) + 25
    covered = ((centers >= left) & (centers < left + 200)).int()
    total = nn.functional.pad(covered.cumsum(dim=1), (0, 0, 1, 0))
    windows = total[:, DURATION:] - total[:, :-DURATION]
    return nn.functional.pad(windows == DURATION, (0, 0, DURATION - 1, 0))


@torch.inference_mode()
def assess(models, forecast, first, device, count=96):
    x, y = dataset(first, count, device)
    baseline = sum(m(x)[0].sigmoid() for m in models) / 2
    new = forecast(x)[0].sigmoid()

    def score(mask):
        target = y[mask]
        return {
            "observations": target.numel(),
            "frequency": target.mean().item(),
            "original": (baseline[mask] - target).square().mean().item(),
            "forecast": (new[mask] - target).square().mean().item(),
        }

    return {
        "first": first,
        "layouts": count,
        "all": score(slice(None)),
        "blackout": score(sustained(x)),
    }


def restore(path, checkpoint):
    if path.is_symlink() or memory.deep.replay.snapshot(path) != checkpoint:
        raise ValueError("Forecast digest mismatch")
    model = Forecast()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite forecast")
    return model.eval()


def parse(strategy):
    values = tuple(map(int, strategy.split(",")))
    depth, exposure, margin, window, wall, cap = values
    if not (
        6 <= depth <= 26
        and 0 <= exposure <= 1000
        and 1 <= margin <= 25
        and 0 <= window <= 26
        and 0 <= wall <= 1000
        and 0 <= cap <= 100000
    ):
        raise ValueError("Invalid escape settings")
    return values


def choose(lane, masks, risk, settings, *, extended=False):
    """Python reference for the independent native planner."""
    depth, exposure, margin, window, wall, cap = settings
    reach = 1 << lane
    layers = []
    for blocked in masks:
        reach = memory.expand(reach) & (memory.deep.ALL ^ blocked)
        if not reach:
            break
        layers.append(reach)
    if not layers:
        return 0
    depth = min(depth, len(layers))
    safe = layers[-1]
    for previous in reversed(layers[depth - 1 : -1]):
        safe = memory.expand(safe) & previous

    def merged(part):
        obstacles = 1 << LANES
        for mask in part:
            obstacles |= mask
        return obstacles

    end = min(depth + window, len(layers)) if extended else depth + window
    part = masks[max(0, depth - window - 1) : end]
    obstacles = merged(part)
    segments = []
    segment_weight = 0
    if extended:
        segment_weight, cap = cap, 2**31 - 1
        split = len(part) // 3
        last = len(part) - split
        segments = [merged(part[:split]), merged(part[split:last]), merged(part[last:])]

    def clearance(j, obstacles):
        left = j - (obstacles & ((1 << j) - 1)).bit_length()
        east = obstacles >> j
        right = (east & -east).bit_length() - 2
        return min(left, right, margin)

    def cost(j):
        edge = max(0, 10 - min(j, LANES - 1 - j))
        return (
            min(cap, int(float(risk[j]) + 0.5))
            + edge * wall
            + 10 * abs(j - lane)
            - 100 * clearance(j, obstacles)
            - segment_weight * sum(clearance(j, mask) for mask in segments)
        )

    risk = risk * float(exposure) * 100.0
    goal = min((j for j in range(LANES) if safe & (1 << j)), key=cost)
    safe = 1 << goal
    for previous in reversed(layers[: depth - 1]):
        safe = memory.expand(safe) & previous
    lanes = memory.deep.targets(lane)
    return min(
        (a for a, j in enumerate(lanes) if safe & (1 << j)),
        key=lambda a: abs(lanes[a] - goal),
    )


class Controller:
    def __init__(self, model, strategy):
        self.model = model
        self.settings = parse(strategy)

    def begin_flight(self):
        tracker = memory.Tracker()
        state = None

        @torch.inference_mode()
        def action(lane, contacts, left):
            nonlocal state
            fresh, hidden = tracker.update(contacts, left)
            inputs = memory.inputs(left, contacts, hidden, fresh)
            x = torch.tensor(inputs, dtype=torch.float32).view(1, 1, -1)
            logits, state = self.model(x, state)
            return choose(
                lane,
                memory.motion.forecast(tracker.tracks),
                logits.sigmoid().flatten().numpy(),
                self.settings,
            )

        return action
