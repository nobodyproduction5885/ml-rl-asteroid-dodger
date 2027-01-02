"""Predictive escape development and single, independent Endurance comparison."""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from hashlib import sha256
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import blackout
from scripts import endurance_attacks as attacks
from scripts import endurance_champion as registry

q, e = registry.q, registry.e
LIMIT = e.STAGES[-1]
SIZE = 10_000
TARGETS = (821008, 821009, 821010, 821011, 821012)
# Fixed shortlist from development flights. Depth, exposure gain, clearance,
# crossing window, edge penalty and maximum exposure cost.
STRATEGIES = (
    "19,10,7,13,20,1000",
    "12,14,7,7,90,1400",
    "14,12,7,10,90,1200",
    "14,12,7,9,30,1200",
    "15,12,7,9,90,1200",
    "15,20,7,8,90,200",
    "16,20,8,8,60,200",
    "15,20,7,8,0,150",
    "17,25,9,8,90,300",
    "17,36,8,8,45,200",
)


def inputs(champion, previous, start):
    manifest = json.loads((champion / "champion.json").read_bytes())
    path = champion.parent / "qualification.json"
    if manifest["schema"] != 1 or q.digest(path) != manifest["qualification_sha256"]:
        raise ValueError("Expected the original verified selector bundle")
    report = json.loads(path.read_bytes())
    old = json.loads((previous / "results.json").read_bytes())
    if (
        report["settings"]["previous"] != q.digest(previous / "results.json")
        or old["schema"] != 10
        or report["decision"] != q.decide(report["cohorts"])
        or manifest["decision"] != report["decision"]
        or report["decision"]["champion"] != "selector"
        or report["champion"]["sha256"] != manifest["selector"]["sha256"]
        or manifest["profile"] != report["profile"]
        or manifest["risk"] != [r["checkpoint"] for r in report["risks"]]
        or not 950001 <= start <= 2**31
        or start <= report["settings"]["start"] + 6000
    ):
        raise ValueError("Mismatched history, champion or seed range")
    historical = {
        c["seed"]: c["results"]["selected"]
        for c in old["cases"]
        if 0 < c["diagnosis"].get("selected", {}).get("warning", 0) <= 8
    }
    if list(historical) != report["training"]["history"] or len(historical) != 8:
        raise ValueError("Unexpected source failures")
    models, _ = registry.load(champion)
    selector = registry.restore(champion / "selector.pth", manifest["selector"])
    return models, selector, e.a.Profile(**manifest["profile"]), historical


def same(run, key, value):
    if e.cache(run, key, lambda: value) != value:
        raise ValueError(f"Changed inputs or results for {key}")
    return value


def run_campaign(champion, previous, output, start=950001, resume=None):
    torch.set_num_threads(1)
    device = e.hardware.select_device("cuda")
    models, selector, profile, historical = inputs(champion, previous, start)
    for model in models:
        model.to(device)
    run = resume.resolve() if resume else e.lab.new_run(output)
    if run.is_relative_to(ROOT) or (resume and not (run / "settings.json").is_file()):
        raise ValueError("Expected an external run")
    print("Run", run, flush=True)
    fingerprint = e.lab.source_info(
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "scripts").glob("*.rs")),
    )
    settings = same(
        run,
        "settings",
        {
            "start": start,
            "count": SIZE,
            "version": fingerprint["inputs_sha256"],
            "python": fingerprint["python"],
            "numpy": q.np.__version__,
            "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
            "device": e.hardware.describe(device),
            "source": q.digest(champion / "champion.json"),
            "previous": q.digest(previous / "results.json"),
        },
    )
    engine = q.compile_engine(run)

    def fit():
        model, record = blackout.train(940001, device)
        path = run / "forecast.pth"
        torch.save(model.cpu().state_dict(), path)
        return dict(**record, checkpoint=e.deep.replay.snapshot(path))

    training = e.cache(run, "training", fit)
    forecast = blackout.restore(run / "forecast.pth", training["checkpoint"]).to(device)
    print("Training", training, flush=True)

    def play(seeds, strategies=(), factory=q.Stream, limit=LIMIT):
        return q.batch(
            engine,
            seeds,
            models,
            profile,
            [selector],
            limit,
            forecasts=forecast,
            strategies=strategies,
            stream_factory=factory,
        )

    def simulate(seeds, factory):
        outcomes, _ = play(seeds, factory=factory, limit=attacks.LIMIT)
        return [outcomes[s] for s in seeds]

    generators = {}
    for i, family in enumerate(attacks.FAMILIES):
        generators[family] = e.cache(
            run,
            family,
            lambda name=family, seed=start + 100 * i: attacks.train(
                name, seed, simulate
            ),
        )

    # Reproduce the champion's crash outcomes from tick zero. The prior
    # pilot and champion can follow different paths to the same crash.
    old, _ = play(list(historical), STRATEGIES)
    targets = [
        s
        for s, r in historical.items()
        if old[s][1]["collision"]
        and old[s][1]["ticks"] == r["ticks"]
        and old[s][1]["warning"] <= 8
    ]
    if tuple(targets) != TARGETS:
        raise ValueError("Historical short-warning failures changed")
    eligible = [
        name
        for i, name in enumerate(STRATEGIES)
        if all(old[s][i + 2]["ticks"] > old[s][1]["ticks"] for s in targets)
    ]
    if not eligible:
        raise ValueError("No strategy passed the five historical impact times")
    print("Eligible", eligible, flush=True)

    def evaluate(
        first,
        size,
        strategies,
        factory=q.Stream,
        limit=LIMIT,
        verify=False,
        tag="batch",
    ):
        cases = []
        for off in range(0, size, q.BATCH):
            seeds = list(range(first + off, first + min(off + q.BATCH, size)))
            key = f"{tag}-{seeds[0]}"

            def generate(seeds=seeds):
                out, paths = play(seeds, strategies, factory, limit)
                return [
                    {
                        "seed": s,
                        "results": out[s],
                        "paths": [sha256(p).hexdigest() for p in paths[s]],
                    }
                    for s in seeds
                ]

            if verify and not (run / f"{key}.json").is_file():
                raise ValueError("Missing batch for replay")
            batch = e.cache(run, key, generate)
            if [c["seed"] for c in batch] != seeds or any(
                len(c["results"]) != len(strategies) + 2 for c in batch
            ):
                raise ValueError("Incomplete paired batch")
            if verify and batch != generate():
                raise ValueError(f"Replay mismatch in {key}")
            cases.extend(batch)
            if verify and (len(cases) % 1024 == 0 or len(cases) == size):
                print("Reproduced", len(cases), flush=True)
        return cases

    def validation(verify=False):
        cases = evaluate(start + 1000, 512, eligible, verify=verify)
        rows = [c["results"] for c in cases]
        ranking = {
            name: q.summary(rows, i)
            for i, name in enumerate(["safe", "incumbent"] + eligible)
        }
        choice = select(eligible, ranking)
        frozen = same(
            run,
            "frozen",
            {
                "training": training["checkpoint"],
                "settings": settings,
                "validation": ranking,
                "strategy": choice,
            },
        )
        print("Frozen", choice, ranking, flush=True)
        return frozen

    frozen = validation()
    chosen = frozen["strategy"]
    challenge = {}
    for i, (family, generator) in enumerate(generators.items()):

        def factory(seed, name=family, params=generator["params"]):
            return attacks.Attack(seed, name, params)

        heldout = start + 2000 + 256 * i

        def stress(draw, heldout=heldout):
            rows = [
                c["results"]
                for c in evaluate(heldout, 128, [chosen], draw, attacks.LIMIT)
            ]
            return {
                name: q.summary(rows, j)
                for j, name in enumerate(["safe", "incumbent", "predictive"])
            }

        initial = evaluate(
            heldout,
            128,
            [chosen],
            lambda s, name=family: attacks.Attack(s, name, [0.5] * 5),
            attacks.LIMIT,
            tag="initial",
        )
        challenge[family] = {
            "first": heldout,
            "layouts": 128,
            "initial": q.summary([c["results"] for c in initial], 1),
            "trained": stress(factory),
        }
    print("Adversarial results", challenge, flush=True)
    calibration = e.cache(
        run,
        "blackouts",
        lambda: blackout.assess(models, forecast, start + 3000, device),
    )
    print("Blackouts", calibration, flush=True)

    development = {}
    for s in historical:
        development[s] = {
            "original": historical[s]["ticks"],
            "incumbent": old[s][1],
            "predictive": old[s][2 + STRATEGIES.index(chosen)],
        }
    # Every cohort is disjoint. Only the following comparison can promote.
    first = start + 10000
    cases = evaluate(first, SIZE, [chosen])
    results = score(cases, first)
    print("Independent results", results, flush=True)

    # Re-read all weights before the second pass. Validation includes all
    # candidates, held-out replay uses only the frozen choice.
    models, selector, profile, _ = inputs(champion, previous, start)
    for model in models:
        model.to(device)
    forecast = blackout.restore(run / "forecast.pth", training["checkpoint"]).to(device)
    validation(verify=True)
    repeated = evaluate(first, SIZE, [chosen], verify=True)
    if score(repeated, first) != results:
        raise ValueError("Replay changed the decision")
    print("Reproduced 512 validation and 10000 qualification layouts", flush=True)
    cleared = [c for c in cases if e.a.cleared(c["results"][2], LIMIT)]
    witness = None
    if cleared:
        case = cleared[0]
        s = case["seed"]
        offset = (s - first) // q.BATCH * q.BATCH
        _, paths = play(
            range(first + offset, first + min(SIZE, offset + q.BATCH)), [chosen]
        )
        path = paths[s][2]
        if sha256(path).hexdigest() != case["paths"][2]:
            raise ValueError("Winning path changed")
        trace = verify_clear(s, path)
        same(run, "first-clear", trace)
        witness = {"seed": s, "ticks": len(path), "sha256": case["paths"][2]}
    report = {
        "settings": settings,
        "training": training,
        "generators": generators,
        "validation": frozen["validation"],
        "strategy": chosen,
        "development": development,
        "challenges": challenge,
        "calibration": calibration,
        "comparison": results,
        "first_clear": witness,
        "reproduced": {"validation": 512, "qualification": SIZE},
    }
    dest = run / "qualification.json"
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    if dest.exists() and dest.read_bytes() != data:
        raise ValueError("Refusing to change a completed qualification")
    dest.write_bytes(data)
    if results["promoted"]:
        export(run, champion, frozen)
    print(
        "Report",
        dest,
        "First clear",
        witness,
        "Promoted",
        results["promoted"],
        flush=True,
    )
    return run


def select(eligible, ranking):
    # Prefer profiles that match or reduce short warnings in validation.
    passing = [
        name
        for name in eligible
        if ranking[name]["late"] <= ranking["incumbent"]["late"]
    ]
    return max(passing or eligible, key=lambda name: ranking[name]["mean"])


def score(cases, first):
    if [c["seed"] for c in cases] != list(range(first, first + SIZE)):
        raise ValueError("Missing, repeated or reordered independent layouts")
    rows = [c["results"] for c in cases]
    comparison = q.compare([r[1:] for r in rows], first)
    baseline = comparison.pop("planner")
    challenger = comparison.pop("selector")
    gates = q.promotion_gates(baseline, challenger, comparison["interval"])
    return dict(
        first=first,
        safe=q.summary(rows, 0),
        incumbent=baseline,
        predictive=challenger,
        gates=gates,
        promoted=all(gates.values()),
        **comparison,
    )


def verify_clear(seed, path):
    """Replay every move against the original Python simulator."""
    env = e.motion.MotionArena("Endurance", seed)
    env.max_timesteps = LIMIT
    if len(path) != LIMIT:
        raise ValueError("Incomplete flight")
    moves = []
    for t, lane in enumerate(path, 1):
        dx = lane - env.player_x // 5
        if abs(dx) > 1:
            raise ValueError("Impossible movement")
        action = (0, -1, 1).index(dx)
        _, _, done, info = env.step(action)
        if env.player_x != lane * 5 or info["collision"] or done != (t == LIMIT):
            raise ValueError(f"Invalid survival at tick {t}")
        moves.append(action)
    return {"seed": seed, "ticks": LIMIT, "actions": moves}


def export(run, champion, frozen):
    """Publish a new verified local bundle only. Keep the predecessor intact."""
    manifest = json.loads((champion / "champion.json").read_bytes())
    final = run / "endurance-champion"
    with tempfile.TemporaryDirectory(dir=run) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name in ("risk-1.pth", "risk-2.pth"):
            shutil.copyfile(champion / name, bundle / name)
        shutil.copyfile(run / "forecast.pth", bundle / "forecast.pth")
        record = {
            "schema": 2,
            "reference": "safe",
            "risk": manifest["risk"],
            "strategy": frozen["strategy"],
            "forecast": frozen["training"],
            "previous": q.digest(champion / "champion.json"),
            "qualification_sha256": q.digest(run / "qualification.json"),
        }
        data = (json.dumps(record, indent=2) + "\n").encode()
        (bundle / "champion.json").write_bytes(data)
        registry.load(bundle)
        if final.exists():
            if final.is_symlink() or (final / "champion.json").read_bytes() != data:
                raise ValueError("Existing champion changed")
            registry.load(final)
        else:
            bundle.rename(final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--previous", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    parser.add_argument("--seed", type=int, default=950001)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    run_campaign(args.champion, args.previous, args.output, args.seed, args.resume)
