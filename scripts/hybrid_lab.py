"""Select a guarded pilot on ordinary and Veil development flights."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import emergence
from scripts import predictive_lab as previous

q, e = previous.q, previous.e
STAGES = (*e.STAGES, 30720)
LIMIT = STAGES[-1]
SIZE = 25000
BATCH = 64
TRAIN = 1100001
START = 1200001
OFFSET = 100000
# Predictive settings followed by the minimum local probability spread
# (basis points) required to override the incumbent's action.
PROFILES = (
    "15,20,9,9,45,2000@1500",
    "15,20,9,9,45,2000@1200",
    "15,20,9,9,45,2000@1750",
    "15,22,9,9,45,2000@1500",
    "15,23,9,9,35,2000@1400",
    "16,21,9,10,35,2000@1500",
    "16,20,10,10,45,2000@1600",
    "17,22,10,11,45,2000@1500",
)
CONTROLS = ("safe", "incumbent")


def read_source(champion, source, old, start, device):
    models, selector, profile, historical = previous.inputs(champion, old, start)
    path = source / "qualification.json"
    report = json.loads(path.read_bytes())
    settings = report["settings"]
    if (
        settings["source"] != q.digest(champion / "champion.json")
        or settings["previous"] != q.digest(old / "results.json")
        or report["comparison"]["n"] != previous.SIZE
        or report["comparison"]["first"] + previous.SIZE > TRAIN
        or start < START
        or start + OFFSET + SIZE > 2**31
    ):
        raise ValueError("Mismatched prior campaign or overlapping seeds")
    for name in ("veil", "pincer"):
        if report["generators"][name] != e.cache(source, name, None):
            raise ValueError("Attack history changed")
    frozen = e.cache(source, "frozen", None)
    if (
        frozen["settings"] != settings
        or frozen["training"] != report["training"]["checkpoint"]
    ):
        raise ValueError("Predictive inputs changed")
    base = previous.blackout.restore(source / "forecast.pth", frozen["training"])
    for model in models:
        model.to(device)
    return models, selector, profile, base, report, historical


def summary(rows, index):
    result = q.summary(rows, index)
    result["clears"].append(sum(e.a.cleared(row[index], LIMIT) for row in rows))
    if index >= 2:
        result["incumbent_steps"] = sum(row[index]["incumbent_steps"] for row in rows)
        result["total_steps"] = sum(row[index]["ticks"] for row in rows)
    return result


def rank(rows, profiles=None):
    choices = PROFILES if profiles is None else profiles
    return {name: summary(rows, i) for i, name in enumerate((*CONTROLS, *choices))}


def select(clean, veil, profiles=None):
    """Prefer fewer late crashes on both suites. Break ties in plan order."""
    choices = PROFILES if profiles is None else profiles

    def merit(name):
        # Give each suite equal weight after normalizing to its incumbent.
        return sum(
            table[name]["mean"] / table["incumbent"]["mean"] for table in (clean, veil)
        )

    pool = [
        name for name in choices if clean[name]["late"] < clean["incumbent"]["late"]
    ]
    balanced = [
        name for name in pool if veil[name]["late"] <= veil["incumbent"]["late"]
    ]
    return max(balanced or pool or choices, key=merit)


def assess(cases, first, *, horizon=False):
    size = 50000 if horizon else SIZE
    if [c["seed"] for c in cases] != list(range(first, first + size)):
        raise ValueError("Expected every independent layout once, in order")
    rows = [c["results"] for c in cases]
    result = q.compare([r[1:] for r in rows], first)
    del result["planner"], result["selector"]
    incumbent = summary(rows, 1)
    hybrid = summary(rows, 2)
    gates = q.promotion_gates(incumbent, hybrid, result["interval"])

    def late(outcome):
        return 0 < outcome["warning"] <= 8

    result.update(
        first=first,
        safe=summary(rows, 0),
        incumbent=incumbent,
        hybrid=hybrid,
        gates=gates,
        promoted=all(gates.values()),
        late_only_incumbent=sum(late(a) and not late(b) for _, a, b in rows),
        late_only_hybrid=sum(late(b) and not late(a) for _, a, b in rows),
    )
    return result


def validate_outcomes(batch, seeds, count, limit):
    if [c["seed"] for c in batch] != list(seeds):
        raise ValueError("Out of order or missing layouts")
    for case in batch:
        if len(case["results"]) != count or len(case["paths"]) != count:
            raise ValueError("Incomplete flight")
        for j, r in enumerate(case["results"]):
            ticks = r["ticks"]
            if (
                not 0 < ticks <= limit
                or not 0 <= r["warning"] <= ticks
                or r["collision"] != bool(r["warning"])
                or (not r["collision"] and ticks != limit)
                or (j >= 2 and not 0 <= r["incumbent_steps"] <= ticks)
            ):
                raise ValueError("Invalid flight result")


class Campaign:
    workers = 2

    def __init__(self, run, engine, models, selector, profile, net):
        self.run, self.engine = run, engine
        self.models, self.selector, self.profile, self.net = (
            models,
            selector,
            profile,
            net,
        )

    def play(self, seeds, plans, factory=q.Stream, limit=LIMIT):
        return q.batch(
            self.engine,
            seeds,
            self.models,
            self.profile,
            [self.selector],
            limit,
            forecasts=self.net,
            strategies=plans,
            stream_factory=factory,
        )

    def evaluate(self, first, size, plans, factory=q.Stream, limit=LIMIT, verify=False):
        def process(offset):
            seeds = range(first + offset, first + min(offset + BATCH, size))
            key = f"batch-{seeds[0]}"

            def simulate():
                out, paths = self.play(seeds, plans, factory, limit)
                return [
                    {
                        "seed": s,
                        "results": out[s],
                        "paths": [sha256(p).hexdigest() for p in paths[s]],
                    }
                    for s in seeds
                ]

            if verify and not (self.run / f"{key}.json").is_file():
                raise ValueError("Missing qualification batch")
            cases = e.cache(self.run, key, simulate)
            validate_outcomes(cases, seeds, 2 + len(plans), limit)
            if verify and cases != simulate():
                raise ValueError(f"Qualification changed at {key}")
            return cases

        cases = []
        with ThreadPoolExecutor(max_workers=self.workers) as workers:
            for batch in workers.map(process, range(0, size, BATCH)):
                cases.extend(batch)
                if len(cases) % 2048 == 0 or len(cases) == size:
                    print(
                        "Replayed" if verify else "Scored",
                        first,
                        len(cases),
                        flush=True,
                    )
        return cases

    def validation(self, start, veil, verify=False):
        clean = self.evaluate(start, 1024, PROFILES, verify=verify)
        attack = self.evaluate(start + 2000, 512, PROFILES, veil, 2048, verify)
        ranks = [rank([c["results"] for c in cases]) for cases in (clean, attack)]
        return {"ordinary": ranks[0], "veil": ranks[1], "strategy": select(*ranks)}

    def clears(self, cases, first, strategy):
        """Independently confirm all new upper milestones in Python physics."""
        witnesses = []
        for off in range(0, len(cases), BATCH):
            group = cases[off : off + BATCH]
            if not any(
                e.a.cleared(r, e.STAGES[-1]) for c in group for r in c["results"]
            ):
                continue
            _, paths = self.play(
                range(first + off, first + off + len(group)), [strategy]
            )
            for c in group:
                for i, r in enumerate(c["results"]):
                    if not e.a.cleared(r, e.STAGES[-1]):
                        continue
                    s = c["seed"]
                    path = paths[s][i]
                    if sha256(path).hexdigest() != c["paths"][i]:
                        raise ValueError("Clear route mismatch")
                    verify_path(s, path, r)
                    witnesses.append(
                        {
                            "seed": s,
                            "pilot": (*CONTROLS, "hybrid")[i],
                            "ticks": r["ticks"],
                            "collision": r["collision"],
                            "path": list(path),
                        }
                    )
        return witnesses


def verify_path(seed, path, result):
    env = e.motion.MotionArena("Endurance", seed)
    env.max_timesteps = LIMIT
    if len(path) != result["ticks"] or (not result["collision"] and len(path) != LIMIT):
        raise ValueError("Incomplete trajectory")
    for t, j in enumerate(path, 1):
        dx = j - env.player_x // 5
        if abs(dx) > 1:
            raise ValueError("Unreachable ship lane")
        _, _, done, info = env.step((0, -1, 1).index(dx))
        if (
            env.player_x != j * 5
            or done != (t == len(path))
            or info["collision"] != (t == len(path) and result["collision"])
        ):
            raise ValueError(f"Replay disagreement at {seed}, tick {t}")


def register(run, champion, training, choice):
    report = json.loads((run / "qualification.json").read_bytes())
    result = report["comparison"]
    if not result.get("promoted"):
        raise ValueError("Unqualified hybrid")
    horizon = report["settings"].get("campaign") == "horizon"
    size = 50000 if horizon else SIZE
    if (
        not all(result["gates"].values())
        or result["n"] != size
        or report["reproduced"]["qualification"] != size
        or report["validation"]["strategy"] != choice
        or report["training"] != training
        or report["settings"]["champion"] != q.digest(champion / "champion.json")
    ):
        raise ValueError("Unqualified hybrid")
    original = json.loads((champion / "champion.json").read_bytes())
    relay = horizon or report["settings"].get("campaign") == "relay"
    if original["schema"] != (3 if relay else 1):
        raise ValueError("Unexpected incumbent schema")
    if relay:
        if result["gates"] != q.promotion_gates(
            result["incumbent"], result["hybrid"], result["interval"]
        ) or report["reproduced"]["validation"] != (4096 if horizon else 1536):
            raise ValueError("Inconsistent relay promotion")
        previous.registry.load(champion)
    with tempfile.TemporaryDirectory(dir=run) as tmp:
        bundle = Path(tmp) / "bundle"
        bundle.mkdir()
        for name in ("risk-1.pth", "risk-2.pth", "selector.pth"):
            shutil.copyfile(champion / name, bundle / name)
        shutil.copyfile(run / "emergence.pth", bundle / "emergence.pth")
        if relay:
            dest = bundle / "incumbent.pth"
            shutil.copyfile(champion / "emergence.pth", dest)
            if q.digest(dest) != original["forecast"]["sha256"]:
                raise ValueError("Changed incumbent forecast")
            original["incumbent"] = e.deep.replay.snapshot(dest)
            original["incumbent_strategy"] = original["strategy"]
        original.update(
            schema=5 if horizon else 4 if relay else 3,
            forecast=training["checkpoint"],
            strategy=choice,
            previous=q.digest(champion / "champion.json"),
            qualification_sha256=q.digest(run / "qualification.json"),
        )
        original["decision"] = {"champion": "hybrid", "gates": result["gates"]}
        data = (json.dumps(original, indent=2) + "\n").encode()
        (bundle / "champion.json").write_bytes(data)
        previous.registry.load(bundle)
        dest = run / "endurance-champion"
        if dest.exists():
            if dest.is_symlink() or (dest / "champion.json").read_bytes() != data:
                raise ValueError("Refusing to replace another champion")
            previous.registry.load(dest)
        else:
            bundle.rename(dest)


def run_campaign(champion, source, old, output, start=START, resume=None):
    torch.set_num_threads(1)
    device = e.hardware.select_device("cuda")
    args = champion, source, old, start, device
    models, selector, profile, base, prior, history = read_source(*args)
    run = resume.resolve() if resume else e.lab.new_run(output)
    if run.is_relative_to(ROOT) or (resume and not (run / "settings.json").is_file()):
        raise ValueError("Use a private external campaign folder")
    print("Run", run, flush=True)
    fingerprint = e.lab.source_info(
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "scripts").glob("*.rs")),
    )
    settings = previous.same(
        run,
        "settings",
        {
            "source": q.digest(source / "qualification.json"),
            "champion": q.digest(champion / "champion.json"),
            "previous": q.digest(old / "results.json"),
            "start": start,
            "count": SIZE,
            "batch": BATCH,
            "device": e.hardware.describe(device),
            "python": fingerprint["python"],
            "numpy": q.np.__version__,
            "code": fingerprint["inputs_sha256"],
            "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        },
    )
    params = prior["generators"]["veil"]["params"]
    veil = partial(emergence.Attack, family="veil", params=params)

    def train():
        net, details = emergence.fit(base, TRAIN, params, device)
        path = run / "emergence.pth"
        torch.save(net.cpu().state_dict(), path)
        return {**details, "checkpoint": e.deep.replay.snapshot(path)}

    training = e.cache(run, "training", train)
    print(training, flush=True)
    engine = q.compile_engine(run)

    def load():
        forecast = previous.blackout.restore(
            run / "emergence.pth", training["checkpoint"]
        ).to(device)
        return Campaign(run, engine, models, selector, profile, forecast)

    session = load()
    validation = session.validation(start, veil)
    frozen = previous.same(
        run,
        "frozen",
        {"training": training["checkpoint"], "settings": settings, **validation},
    )
    chosen = frozen["strategy"]
    print("Frozen", chosen, validation, flush=True)
    first = start + OFFSET
    cases = session.evaluate(first, SIZE, [chosen])
    result = assess(cases, first)
    print("Qualification", result, flush=True)

    # Hold out attack seeds separately. They never replace ordinary layouts.
    stress = {}
    for i, name in enumerate(("veil", "pincer")):
        attack = partial(
            emergence.Attack, family=name, params=prior["generators"][name]["params"]
        )
        seeds = start + 4000 + 2000 * i
        attacked = session.evaluate(seeds, 1024, [chosen], attack, 2048)
        stress[name] = {
            "first": seeds,
            "count": len(attacked),
            "pilots": {
                key: summary([c["results"] for c in attacked], j)
                for j, key in enumerate((*CONTROLS, "hybrid"))
            },
        }
    print("Stress", stress, flush=True)
    old_results, _ = session.play(list(history), [chosen])
    models, selector, profile, _, _, _ = read_source(*args)
    replay = load()
    if replay.validation(start, veil, True) != validation:
        raise ValueError("Validation mismatch")
    repeated = replay.evaluate(first, SIZE, [chosen], verify=True)
    if assess(repeated, first) != result:
        raise ValueError("Qualification mismatch")
    witnesses = replay.clears(cases, first, chosen)
    previous.same(run, "long-flights", witnesses)
    report = {
        "settings": settings,
        "training": training,
        "validation": validation,
        "stages": STAGES,
        "stress": stress,
        "history": old_results,
        "comparison": result,
        "reproduced": {"validation": 1536, "qualification": len(repeated)},
        "verified_long_flights": len(witnesses),
        "long_flights_sha256": q.digest(run / "long-flights.json"),
    }
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    path = run / "qualification.json"
    if path.exists() and path.read_bytes() != data:
        raise ValueError("Refusing to alter an existing qualification")
    path.write_bytes(data)
    if result["promoted"]:
        register(run, champion, training, chosen)
    print(
        "Verified",
        path,
        "long flights",
        len(witnesses),
        "promoted",
        result["promoted"],
        flush=True,
    )
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=START)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--resume", type=Path)
    cli = parser.parse_args()
    run_campaign(
        cli.champion, cli.source, cli.previous, cli.output, cli.seed, cli.resume
    )
