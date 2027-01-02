"""Frozen Endurance qualification with batched causal GRU observations."""

from __future__ import annotations

import argparse
import json
import struct
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import escape_lab as e  # noqa: E402

ENGINE = ROOT / "scripts/endurance.rs"
BLOCK = 512
BATCH = 32
N = 5
SIZES = (100, 500, 2000)
DRAW = struct.Struct("<hhbb")
LANE_BYTE = bytes(i & 127 for i in range(256))
DELEGATED = bytes(i >> 7 for i in range(256))


class Stream:
    """Retain unused draws across chunks so ordering matches Rock.respawn."""

    def __init__(self, seed):
        self.rng = Random(seed)
        self.pending = bytearray()

    def supply(self):
        rng = self.rng
        while len(self.pending) < 288 * DRAW.size:
            x, y, vy = rng.randint(12, 428), rng.randint(-320, -12), rng.randint(7, 15)
            vx = rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
            self.pending.extend(DRAW.pack(x, y, vx, vy))
        return self.pending

    def consume(self, count):
        del self.pending[: count * DRAW.size]


def read(pipe, n):
    data = pipe.read(n)
    if len(data) != n:
        raise RuntimeError("Truncated simulation response")
    return data


def flat(model):
    return (
        torch.cat([p.detach().cpu().flatten() for p in model.parameters()])
        .numpy()
        .astype("<f4")
        .tobytes()
    )


@torch.inference_mode()
def batch(
    engine,
    seeds,
    models,
    profile,
    players,
    limit,
    recorded=None,
    *,
    forecasts=None,
    strategies=(),
    stream_factory=Stream,
    incumbent=None,
):
    """All recurrent predictors consume only visible sensor histories."""
    if limit % BLOCK or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Use distinct seeds and whole blocks")
    if strategies and (not players or forecasts is None):
        raise ValueError("Predictive flights require a reference and forecast")
    if incumbent is not None:
        from scripts.emergence import policy_parts

        if len(players) != 1 or not strategies or any("@" not in s for s in strategies):
            raise ValueError("Expected a hybrid incumbent and gated challengers")
        incumbent_net, incumbent_strategy = incumbent
        policy_parts(incumbent_strategy)
    if strategies:
        from scripts.blackout import parse

        for strategy in strategies:
            if strategy.startswith("H"):
                from scripts.emergence import horizon_parts

                if incumbent is None:
                    raise ValueError("Horizon requires both forecasts")
                horizon_parts(strategy)
            elif "@" in strategy:
                from scripts.emergence import policy_parts

                if len(players) != 1:
                    raise ValueError("Hybrid needs exactly one incumbent")
                policy_parts(strategy)
            else:
                parse(strategy)
    hybrid = {i for i, name in enumerate(strategies, 1 + len(players)) if "@" in name}
    delegated = {s: {i: 0 for i in hybrid} for s in seeds}
    count = len(players) + len(strategies)
    cmd = [
        str(engine),
        str(len(seeds)),
        str(limit // BLOCK),
        str(len(players)),
        str(profile.gain),
        str(profile.cap),
        *(["--incumbent", incumbent_strategy] if incumbent is not None else []),
        *map(str, strategies),
    ]
    device = next(models[0].parameters()).device
    active = list(seeds)
    streams = {s: stream_factory(s) for s in seeds}
    states = [None, None]
    forecast_state = None
    incumbent_state = None
    paths = {s: [bytearray() for _ in range(count + 1)] for s in seeds}
    outcomes = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            stdin, stdout = child.stdin, child.stdout
            for player in players:
                stdin.write(flat(player))
            if not count:
                for s in seeds:
                    path = recorded[s] if recorded else b""
                    stdin.write(struct.pack("<I", len(path)) + path)
            for _ in range(limit // BLOCK):
                n = len(active)
                stdin.write(b"".join(streams[s].supply() for s in active))
                stdin.flush()
                for s, used in zip(
                    active, struct.unpack(f"<{n}I", read(stdout, 4 * n))
                ):
                    streams[s].consume(used)
                raw = bytearray(read(stdout, n * BLOCK * 14 * 4))
                x = (
                    torch.frombuffer(raw, dtype=torch.float32)
                    .reshape(n, BLOCK, 14)
                    .to(device)
                )
                risks = []
                for i, model in enumerate(models):
                    logits, states[i] = model(x, states[i])
                    risks.append(logits.sigmoid())
                a, b = risks
                fields = [(a + b) * 0.5, (a - b).abs()]
                if strategies:
                    prediction, forecast_state = forecasts(x, forecast_state)
                    fields.append(prediction.sigmoid())
                if incumbent is not None:
                    prior, incumbent_state = incumbent_net(x, incumbent_state)
                    fields.append(prior.sigmoid())
                values = torch.cat(fields, dim=2).cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Non-finite recurrent prediction")
                stdin.write(memoryview(values).cast("B"))
                stdin.flush()
                if not count:
                    continue
                keep = []
                for i, s in enumerate(active):
                    warnings = struct.unpack(
                        f"<{count+1}I", read(stdout, 4 * (count + 1))
                    )
                    for j, path in enumerate(paths[s]):
                        lanes = read(stdout, BLOCK).rstrip(b"\xff")
                        if j in hybrid:
                            delegated[s][j] += lanes.translate(DELEGATED).count(1)
                            lanes = lanes.translate(LANE_BYTE)
                        path.extend(lanes)
                    outcomes[s] = [
                        dict(ticks=len(path), warning=w, collision=bool(w))
                        for path, w in zip(paths[s], warnings)
                    ]
                    for j in hybrid:
                        outcomes[s][j]["incumbent_steps"] = delegated[s][j]
                    if 0 in warnings:
                        keep.append(i)
                if not keep:
                    break
                if len(keep) != n:
                    states = [h[:, keep, :].contiguous() for h in states]
                    if forecast_state is not None:
                        forecast_state = forecast_state[:, keep, :].contiguous()
                    if incumbent_state is not None:
                        incumbent_state = incumbent_state[:, keep, :].contiguous()
                    active = [active[i] for i in keep]
            if not count:
                for s in seeds:
                    warning, n = struct.unpack("<II", read(stdout, 8))
                    rows = np.frombuffer(read(stdout, 4 * 26 * n), dtype="<f4").reshape(
                        n, 26
                    )
                    outcomes[s] = (warning, rows)
            stdin.close()
            if child.wait() != 0:
                raise RuntimeError("Simulation failed")
        finally:
            if child.poll() is None:
                child.kill()
    return outcomes, paths


def compile_engine(run):
    path = run / ("endurance.exe" if sys.platform == "win32" else "endurance")
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2021",
            "-O",
            "-D",
            "warnings",
            str(ENGINE),
            "-o",
            str(path),
        ],
        check=True,
    )
    return path


def collect(engine, models, profile, start, size):
    warnings = []
    samples = []
    for off in range(0, size, BATCH):
        seeds = range(start + off, start + min(off + BATCH, size))
        results, _ = batch(engine, seeds, models, profile, [], 2048)
        for warning, rows in results.values():
            warnings.append(warning)
            samples.append(rows)
        print("Training layouts", len(samples), flush=True)
    return np.concatenate(samples), dict(
        layouts=len(samples),
        late=sum(0 < w <= 8 for w in warnings),
        other=sum(w > 8 for w in warnings),
        clear=warnings.count(0),
    )


def fit(rows, start, device):
    """Five independent parameter sets, one large matrix batch per layer."""
    if not len(rows) or not np.isfinite(rows).all():
        raise ValueError("Invalid replay samples")
    x, y = torch.tensor(rows, device=device).split([24, 2], dim=1)
    pilots = nn.ModuleList()
    for seed in range(start, start + N):
        torch.manual_seed(seed)
        pilots.append(e.network())
    pilots.to(device)
    meters = [e.hardware.TrainingMeter(m, device) for m in pilots]
    opt = torch.optim.Adam(pilots.parameters(), lr=0.004)
    for _ in range(100):
        opt.zero_grad(set_to_none=True)
        w, b, u, c = [
            torch.stack(items) for items in zip(*(m.parameters() for m in pilots))
        ]
        hidden = nn.functional.silu(torch.matmul(x, w.transpose(1, 2)) + b[:, None, :])
        predictions = torch.bmm(hidden, u.transpose(1, 2)) + c[:, None, :]
        loss = (predictions - y).square().mean(dim=(1, 2)).sum()
        loss.backward()
        opt.step()
    metrics = [meter.finish(pilot) for meter, pilot in zip(meters, pilots)]
    return list(pilots.cpu().eval()), metrics


def summary(rows, index):
    pilot = [row[index] for row in rows]
    return dict(
        mean=sum(r["ticks"] for r in pilot) / len(pilot),
        clears=[sum(e.a.cleared(r, n) for r in pilot) for n in e.STAGES],
        late=sum(0 < r["warning"] <= 8 for r in pilot),
        crashes=sum(r["collision"] for r in pilot),
    )


def compare(rows, seed):
    """Paired layout bootstrap. Only the predeclared final cohort can promote."""
    diff = np.array([r[1]["ticks"] - r[0]["ticks"] for r in rows])
    rng = np.random.default_rng(seed)
    draws = [rng.choice(diff, size=(100, len(diff))).mean(axis=1) for _ in range(100)]
    return dict(
        n=len(rows),
        planner=summary(rows, 0),
        selector=summary(rows, 1),
        mean_delta=float(diff.mean()),
        interval=np.percentile(np.concatenate(draws), [2.5, 97.5]).tolist(),
        wins=int((diff > 0).sum()),
        losses=int((diff < 0).sum()),
        ties=int((diff == 0).sum()),
    )


def promotion_gates(baseline, selected, interval):
    return dict(
        supported=interval[0] > 0,
        lift=selected["mean"] > 1.05 * baseline["mean"],
        milestones=all(
            a >= b for a, b in zip(selected["clears"], baseline["clears"], strict=True)
        ),
        short_warning=selected["late"] <= baseline["late"],
    )


def decide(scores):
    if [s["n"] for s in scores] != list(SIZES):
        raise ValueError("Incomplete qualification")
    last = scores[-1]
    gates = promotion_gates(last["planner"], last["selector"], last["interval"])
    return dict(gates=gates, champion="selector" if all(gates.values()) else "safe")


def parity(engine, models, profile, player, source):
    """Check historical recorded paths plus fresh comparisons with Python."""
    old = source["cases"][:BATCH]
    seeds = [r["seed"] for r in old]
    outputs, paths = batch(engine, seeds, models, profile, [player], 7680)
    for case in old:
        positions = case["results"]["baseline"]["positions"]
        if paths[case["seed"]][0] != bytes(x // 5 for x in positions[1:]):
            raise ValueError("Historical planner path changed")
    cpu = [e.memory.Memory().eval() for _ in models]
    for m, frozen in zip(cpu, models):
        m.load_state_dict(frozen.state_dict())
    pilots = dict(baseline="safe", selected=e.selector(player, profile))
    pairs = 0
    for s in seeds[:4]:
        case = e.a.fly(s, cpu, pilots, 1024, record=True)
        diag = e.diagnose(case)
        for k, name in enumerate(pilots):
            positions = case["results"][name]["positions"]
            if paths[s][k][:1024] != bytes(x // 5 for x in positions[1:]):
                raise ValueError("Python trajectory disagreement")
            if name in diag and outputs[s][k]["warning"] != diag[name]["warning"]:
                raise ValueError("Python warning disagreement")
            pairs += 1
    return dict(historical=len(old), python_paths=pairs)


def historical(engine, models, profile, old):
    recorded = {}
    expected = {}
    for row in old["cases"]:
        crash = row["diagnosis"].get("selected")
        if crash and 0 < crash["warning"] <= 8:
            seed = row["seed"]
            r = row["results"]["selected"]
            path = r["positions"]
            if (
                not r["collision"]
                or len(path) != r["ticks"] + 1
                or path[0] != 195
                or any(x % 5 or not 0 <= x <= 390 for x in path)
            ):
                raise ValueError("Invalid historical crash")
            recorded[seed] = bytes(x // 5 for x in path[1:])
            expected[seed] = crash["warning"]
    if not recorded:
        raise ValueError("No short-warning cases")
    rows = []
    seeds = list(recorded)
    for i in range(0, len(seeds), BATCH):
        end = i + BATCH
        group = seeds[i:end]
        horizon = max(len(recorded[s]) for s in group) + 96
        limit = ((horizon + BLOCK - 1) // BLOCK) * BLOCK
        results, _ = batch(engine, group, models, profile, [], limit, recorded)
        for s, (warning, samples) in results.items():
            if warning != expected[s]:
                raise ValueError("Historical warning changed")
            rows.append(samples)
    return np.concatenate(rows), seeds


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def qualify(source, previous, parent, start, device, resume=None):
    torch.set_num_threads(1)
    device = e.hardware.select_device(device)
    data, models, profile = e.source_models(source)
    old = json.loads((previous / "results.json").read_bytes())
    original = digest(source / "results.json")
    if (
        old["schema"] != 10
        or old["config"]["source_sha256"] != original
        or start
        <= max(
            old["holdout"] + data["holdout"] + [old["seed"] + 1000, data["seed"] + 200]
        )
        or start < 910001
        or start > 2**31
    ):
        raise ValueError("Use matching source histories and fresh seed blocks")
    run = resume.resolve() if resume else e.lab.new_run(parent)
    if run.is_relative_to(ROOT) or (resume and not (run / "settings.json").is_file()):
        raise ValueError("Expected an external qualification run")
    print("Run", run, flush=True)
    fingerprint = e.lab.source_info(
        Path(__file__),
        ENGINE,
        Path(e.__file__),
        Path(e.a.__file__),
        Path(e.memory.__file__),
        Path(e.motion.__file__),
        Path(e.deep.__file__),
    )
    settings = dict(
        start=start,
        training=e.hardware.describe(device),
        inputs=fingerprint["inputs_sha256"],
        original=original,
        previous=digest(previous / "results.json"),
        rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        numpy=np.__version__,
        python=fingerprint["python"],
    )
    if e.cache(run, "settings", lambda: settings) != settings:
        raise ValueError("Resume inputs changed")
    engine = compile_engine(run)
    for m in models:
        m.to(device)

    def generate():
        replay, seeds = historical(engine, models, profile, old)
        fresh, counts = collect(engine, models, profile, start, 512)
        rows = np.concatenate((fresh, replay))
        pilots, compute = fit(rows, start, device)
        records = []
        for i, model in enumerate(pilots):
            path = run / f"candidate-{i}.pth"
            torch.save(model.state_dict(), path)
            records.append(
                dict(
                    seed=start + i,
                    compute=compute[i],
                    checkpoint=e.deep.replay.snapshot(path),
                )
            )
        return dict(
            layouts=counts,
            history=seeds,
            replayed=len(replay),
            samples=len(rows),
            simultaneous_examples=N * len(rows),
            pilots=records,
        )

    training = e.cache(run, "training", generate)
    print("Training", training, flush=True)
    players = []
    for i, record in enumerate(training["pilots"]):
        path = run / f"candidate-{i}.pth"
        if e.deep.replay.snapshot(path) != record["checkpoint"]:
            raise ValueError("Candidate digest changed")
        model = e.network()
        model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
        players.append(model.eval())
    if len({flat(m) for m in players}) != N or len(players) != N:
        raise ValueError("Expected five distinct candidates")

    def evaluate(first, size, policies):
        rows = []
        for offset in range(0, size, BATCH):
            seeds = list(range(first + offset, first + min(offset + BATCH, size)))

            def simulate():
                results, _ = batch(
                    engine, seeds, models, profile, policies, e.STAGES[-1]
                )
                return [dict(seed=s, results=results[s]) for s in seeds]

            cases = e.cache(run, f"batch-{seeds[0]}", simulate)
            if [c["seed"] for c in cases] != seeds or any(
                len(c["results"]) != 1 + len(policies) for c in cases
            ):
                raise ValueError("Mismatched paired results")
            rows.extend(c["results"] for c in cases)
        return rows

    validation = evaluate(start + 1000, 100, players)
    ranking = [summary(validation, i) for i in range(N + 1)]
    choice = max(range(N), key=lambda i: ranking[i + 1]["mean"])
    frozen = training["pilots"][choice]["checkpoint"]
    if e.cache(run, "frozen", lambda: frozen) != frozen:
        raise ValueError("Selected candidate changed")
    print("Validation", ranking, "Winner", choice, flush=True)
    winner = players[choice]
    checks = parity(engine, models, profile, winner, data)
    print("Parity", checks, flush=True)
    scores = []
    for i, size in enumerate(SIZES):
        first = start + (2 + i) * 1000
        rows = evaluate(first, size, [winner])
        scores.append(dict(first=first, **compare(rows, first)))
        print("Results", scores[-1], flush=True)
    decision = decide(scores)
    champion = frozen if decision["champion"] == "selector" else None
    report = dict(
        settings=settings,
        source=fingerprint,
        training=training,
        validation=ranking,
        choice=choice,
        parity=checks,
        cohorts=scores,
        decision=decision,
        champion=champion,
        risks=data["training"],
        profile=vars(profile),
    )
    (run / "qualification.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Decision", decision, run, flush=True)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=910001)
    parser.add_argument("--device", choices=e.hardware.DEVICES, default="cuda")
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    qualify(
        args.source, args.previous, args.output, args.seed, args.device, args.resume
    )
