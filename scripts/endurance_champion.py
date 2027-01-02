"""Replay the frozen qualification and register a self-contained local champion."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import qualify as q  # noqa: E402

e = q.e


def restore(path, checkpoint):
    if path.is_symlink() or e.deep.replay.snapshot(path) != checkpoint:
        raise ValueError("Selector digest mismatch")
    model = e.network()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError("Non-finite selector")
    return model.eval()


def load(folder):
    """Return a fresh policy for adaptive_lab.fly, with verified risk models."""
    record = json.loads((folder / "champion.json").read_bytes())
    if record["schema"] not in (1, 2, 3, 4, 5) or record["reference"] != "safe":
        raise ValueError("Invalid Endurance record")
    models = []
    for i in range(2):
        path = folder / f"risk-{i+1}.pth"
        if path.is_symlink():
            raise ValueError("Unexpected linked model")
        models.append(e.memory.restore(path, record["risk"][i]))
    if record["schema"] == 2:
        from scripts import blackout

        model = blackout.restore(folder / "forecast.pth", record["forecast"])
        return models, blackout.Controller(model, record["strategy"])
    if record["schema"] in (3, 4, 5):
        from scripts import blackout, emergence

        forecast = blackout.restore(folder / "emergence.pth", record["forecast"])
        selected = restore(folder / "selector.pth", record["selector"])
        policy = e.selector(selected, e.a.Profile(**record["profile"]))
        if record["schema"] in (4, 5):
            prior = blackout.restore(folder / "incumbent.pth", record["incumbent"])
            if record["schema"] == 5:
                return models, emergence.Horizon(prior, forecast, record["strategy"])
            return models, emergence.Relay(
                models,
                policy,
                prior,
                record["incumbent_strategy"],
                forecast,
                record["strategy"],
            )
        return models, emergence.Hybrid(models, policy, forecast, record["strategy"])
    if record["selector"] is None:
        return models, "safe"
    selected = restore(folder / "selector.pth", record["selector"])
    return models, e.selector(selected, e.a.Profile(**record["profile"]))


def confirm(engine, models, profile, players, run, first, count):
    """Rerun every paired layout and check individual outcomes before scoring."""
    rows = []
    for offset in range(0, count, q.BATCH):
        seeds = range(first + offset, first + min(offset + q.BATCH, count))
        results, _ = q.batch(engine, seeds, models, profile, players, e.STAGES[-1])
        expected = [dict(seed=s, results=results[s]) for s in seeds]
        path = run / f"batch-{seeds[0]}.json"
        if not path.is_file() or e.cache(run, path.stem, lambda: []) != expected:
            raise ValueError(f"Qualification replay mismatch at {seeds[0]}")
        rows.extend(results[s] for s in seeds)
    return rows


def register(run, source):
    torch.set_num_threads(1)
    run = run.resolve()
    if run.is_relative_to(ROOT) or not (run / "qualification.json").is_file():
        raise ValueError("Expected external qualification directory")
    report = json.loads((run / "qualification.json").read_bytes())
    settings = report["settings"]
    if settings["original"] != q.digest(source / "results.json"):
        raise ValueError("Source changed")
    data, models, profile = e.source_models(source)
    start = settings["start"]
    device = e.hardware.select_device(settings["training"]["device"].split(":")[0])
    if settings["training"] != e.hardware.describe(device):
        raise ValueError("Replay device changed")
    for m in models:
        m.to(device)
    players = [
        restore(run / f"candidate-{i}.pth", entry["checkpoint"])
        for i, entry in enumerate(report["training"]["pilots"])
    ]
    if len(players) != q.N or len({q.flat(m) for m in players}) != q.N:
        raise ValueError("Invalid candidates")
    with tempfile.TemporaryDirectory(dir=run) as temp:
        engine = q.compile_engine(Path(temp))
        validation = confirm(engine, models, profile, players, run, start + 1000, 100)
        ranking = [q.summary(validation, i) for i in range(q.N + 1)]
        choice = max(range(q.N), key=lambda i: ranking[i + 1]["mean"])
        checkpoint = report["training"]["pilots"][choice]["checkpoint"]
        if (
            choice != report["choice"]
            or ranking != report["validation"]
            or not (run / "frozen.json").exists()
            or checkpoint != e.cache(run, "frozen", lambda: None)
        ):
            raise ValueError("Frozen choice changed")
        candidate = players[choice]
        checks = q.parity(engine, models, profile, candidate, data)
        if checks != report["parity"]:
            raise ValueError("Reference checks changed")
        cohorts = []
        for i, n in enumerate(q.SIZES):
            first = start + (i + 2) * 1000
            rows = confirm(engine, models, profile, [candidate], run, first, n)
            cohorts.append(dict(first=first, **q.compare(rows, first)))
            print("Confirmed", n, flush=True)
        decision = q.decide(cohorts)
        if decision != report["decision"] or cohorts != report["cohorts"]:
            raise ValueError("Qualification scores changed")
        accepted = decision["champion"] == "selector"
        if report["champion"] != (checkpoint if accepted else None):
            raise ValueError("Champion mismatch")
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        record = dict(
            schema=1,
            reference="safe",
            selector=None,
            risk=[],
            profile=vars(profile),
            decision=decision,
            qualification_sha256=q.digest(run / "qualification.json"),
        )
        for i in range(2):
            path = source / f"risk-{i+1}.pth"
            shutil.copyfile(path, bundle / path.name)
            record["risk"].append(data["training"][i]["checkpoint"])
        if accepted:
            dest = bundle / "selector.pth"
            shutil.copyfile(run / f"candidate-{choice}.pth", dest)
            if q.digest(dest) != checkpoint["sha256"]:
                raise ValueError("Selector changed during export")
            record["selector"] = e.deep.replay.snapshot(dest)
        (bundle / "champion.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
        load(bundle)
        final = run / "endurance-champion"
        if final.exists():
            if (
                final.is_symlink()
                or (final / "champion.json").read_bytes()
                != (bundle / "champion.json").read_bytes()
            ):
                raise ValueError("Refusing to replace another champion")
            load(final)
        else:
            bundle.rename(final)
    return final


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path, help="Verify an existing qualification")
    mode.add_argument("--previous", type=Path, help="Start from a schema 10 pilot")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=910001)
    args = parser.parse_args()
    run = args.run or q.qualify(
        args.source, args.previous, args.output, args.seed, "cuda"
    )
    print(register(run, args.source))
