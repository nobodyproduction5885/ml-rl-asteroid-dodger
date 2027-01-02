"""Train an early forecast of crossings with at most eight ticks of warning."""

import numpy as np
import torch
from torch import nn

from scripts import blackout
from scripts.endurance_attacks import Attack, q

memory = blackout.memory
motion = memory.motion
WARNING = 8
LOOKAHEAD = 20


class VeilRock(motion.Rock):
    def respawn(self, rng, width, height, radius):
        self.x, self.y, self.vx, self.vy = q.DRAW.unpack_from(self.stream.supply())
        self.stream.consume(1)


class VeilArena(motion.MotionArena):
    """Same physics and sensors with the frozen generator's spawn stream."""

    def __init__(self, seed, params):
        self.stream = Attack(seed, "veil", params)
        super().__init__("Endurance", seed)

    def _create_asteroid(self):
        rock = VeilRock(0, 0, True)
        rock.stream = self.stream
        rock.respawn(self._rng, self.width, self.height, self.asteroid_radius)
        return rock


def label(targets, now, fresh):
    """Credit only decisions before a first sighting. Never inspect hidden rocks."""
    if not fresh:
        return
    for dt, mask in enumerate(motion.forecast(fresh)[:WARNING], 1):
        if mask:
            for t in range(max(0, now + dt - LOOKAHEAD), min(now, len(targets))):
                targets[t] |= mask


def sequence(seed, veil=None, steps=512):
    env = (
        motion.MotionArena("Endurance", seed) if veil is None else VeilArena(seed, veil)
    )
    tracker = memory.Tracker()
    inputs, targets = [], [0] * steps
    # Background motion continues independently of the ship. Keep 20 extra
    # observations for late labels, never feed them back at decision time.
    for t in range(steps + LOOKAHEAD):
        left = env.fog_left()
        fresh, hidden = tracker.update(env.contacts, left)
        if t < steps:
            inputs.append(memory.inputs(left, env.contacts, hidden, fresh))
        label(targets, t, fresh)
        env.step(0)
    packed = np.frombuffer(
        b"".join(mask.to_bytes(10, "little") for mask in targets), np.uint8
    )
    return (
        np.asarray(inputs, np.float32),
        np.unpackbits(packed.reshape(steps, 10), axis=1, bitorder="little")[:, :79],
    )


def data(first, params, device, count):
    rows = [sequence(first + i, params if i % 3 == 2 else None) for i in range(count)]
    return [
        torch.tensor(np.stack(col), device=device, dtype=torch.float32)
        for col in zip(*rows)
    ]


def fit(base, first, params, device, count=384, epochs=24):
    """Retain normal exposure while adapting to one Veil sequence per three."""
    x, y = data(first, params, device, count)
    torch.manual_seed(first)
    net = blackout.Forecast()
    net.load_state_dict(base.state_dict())
    net.to(device)
    meter = memory.hardware.TrainingMeter(net, device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(epochs):
        if epoch == epochs * 3 // 4:
            optimizer.param_groups[0]["lr"] *= 0.25
        for idx in torch.randperm(count, device=device).split(24):
            inputs, labels = x[idx], y[idx]
            if epoch % 2:
                inputs, labels = blackout.mirror(inputs), labels.flip(-1)
            logits, _ = net(inputs)
            loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
    return net.eval(), {
        "first": first,
        "ordinary": count - count // 3,
        "veil": count // 3,
        "epochs": epochs,
        "frames": count * x.size(1),
        "compute": meter.finish(net),
    }


def policy_parts(strategy):
    profile, sep, threshold = strategy.partition("@")
    if (
        not sep
        or not threshold.isascii()
        or not threshold.isdecimal()
        or not 1 <= int(threshold) <= 10000
    ):
        raise ValueError("Invalid hybrid spread")
    return blackout.parse(profile), int(threshold)


def use_incumbent(lane, risk, depth, threshold):
    local = risk[max(0, lane - depth) : lane + depth + 1]
    return np.float32((local.max() - local.min()) * np.float32(10000)) < threshold


def horizon_parts(strategy):
    """Two planner configurations separated by a local probability threshold."""
    ordinary, sep, fog = strategy.partition("/")
    if not sep or not ordinary.startswith("H") or not fog.startswith("H"):
        raise ValueError("Expected two Horizon profiles")
    base, threshold = policy_parts(ordinary[1:])
    return base, threshold, blackout.parse(fog[1:])


def fog_alert(lane, left, prior, threshold):
    return (
        left - 30 <= 5 * lane + 25 < left + 230
        and prior[lane] * np.float32(10000) >= threshold
    )


class Horizon:
    """Keep both forecasts current. Only steer with the specialist near a risky mask."""

    def __init__(self, prior, specialist, strategy):
        self.nets = prior, specialist
        self.ordinary, self.threshold, self.fog = horizon_parts(strategy)

    def begin_flight(self):
        states = [None, None]
        tracker = memory.Tracker()

        @torch.inference_mode()
        def choose(lane, contacts, left):
            fresh, hidden = tracker.update(contacts, left)
            x = torch.tensor(
                memory.inputs(left, contacts, hidden, fresh), dtype=torch.float32
            ).view(1, 1, -1)
            fields = []
            for i, net in enumerate(self.nets):
                logits, states[i] = net(x, states[i])
                fields.append(logits.sigmoid().flatten().numpy())
            alert = fog_alert(lane, left, fields[0], self.threshold)
            masks = motion.forecast(tracker.tracks, horizon=42)
            return blackout.choose(
                lane,
                masks,
                fields[int(alert)],
                self.fog if alert else self.ordinary,
                extended=True,
            )

        return choose


class Hybrid:
    """Both experts observe the complete flight, even while inactive."""

    def __init__(self, models, selector, forecast, strategy):
        self.models, self.selector, self.forecast = models, selector, forecast
        self.settings, self.threshold = policy_parts(strategy)

    def begin_flight(self):
        state = None
        tracker = memory.Tracker()
        reference = q.e.a.Sensor(self.models)

        @torch.inference_mode()
        def choose(lane, contacts, left):
            nonlocal state
            obs = reference.read(contacts, left)
            fresh, hidden = tracker.update(contacts, left)
            x = torch.tensor(
                memory.inputs(left, contacts, hidden, fresh), dtype=torch.float32
            )
            logits, state = self.forecast(x.view(1, 1, -1), state)
            risk = logits.sigmoid().flatten().numpy()
            if use_incumbent(lane, risk, self.settings[0], self.threshold):
                return self.selector(lane, obs)
            return blackout.choose(lane, obs[0], risk, self.settings)

        return choose


class Relay:
    """Evaluate both forecasts from a common observation history on every tick."""

    def __init__(self, models, selector, prior, old_plan, forecast, strategy):
        self.models, self.selector = models, selector
        self.nets = (forecast, prior)
        self.plans = (policy_parts(strategy), policy_parts(old_plan))

    def begin_flight(self):
        states = [None, None]
        tracker = memory.Tracker()
        reference = q.e.a.Sensor(self.models)

        @torch.inference_mode()
        def choose(lane, contacts, left):
            obs = reference.read(contacts, left)
            fresh, hidden = tracker.update(contacts, left)
            x = torch.tensor(
                memory.inputs(left, contacts, hidden, fresh), dtype=torch.float32
            ).view(1, 1, -1)
            fields = []
            for i, net in enumerate(self.nets):
                logits, states[i] = net(x, states[i])
                fields.append(logits.sigmoid().flatten().numpy())
            for (settings, threshold), risk in zip(self.plans, fields, strict=True):
                if not use_incumbent(lane, risk, settings[0], threshold):
                    return blackout.choose(lane, obs[0], risk, settings)
            return self.selector(lane, obs)

        return choose
