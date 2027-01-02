"""Train against the current hybrid and evaluate a frozen adaptive challenger."""

import argparse
import json
import subprocess
import sys
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import endurance_attacks as attacks
from scripts import hybrid_lab as h

q, e, registry = h.q, h.e, h.previous.registry
START = 1500001
TRAIN = 1400001
# All development, adversary fitting and neural training precede START.
# Profile order is the final tiebreaker. The suffix is in basis points.
PROFILES = (
    "16,24,11,11,45,3000@700",
    "16,27,11,10,45,2200@1000",
    "16,25,11,10,45,2000@1500",
    "16,29,11,10,90,4000@1200",
    "16,30,11,10,110,4000@1200",
    "16,33,12,10,95,4000@1200",
    "16,32,12,10,105,4000@1200",
    "16,40,11,10,130,4000@1200",
)


def load_incumbent(folder, start, device):
    record = json.loads((folder / "champion.json").read_bytes())
    path = folder.parent / "qualification.json"
    report = json.loads(path.read_bytes())
    comparison = report["comparison"]
    gates = q.promotion_gates(
        comparison["incumbent"], comparison["hybrid"], comparison["interval"]
    )
    if (
        record["schema"] != 3
        or record["qualification_sha256"] != q.digest(path)
        or record["decision"] != {"champion": "hybrid", "gates": gates}
        or gates != comparison["gates"]
        or not all(gates.values())
        or not comparison["promoted"]
        or record["strategy"] != report["validation"]["strategy"]
        or record["forecast"] != report["training"]["checkpoint"]
        or comparison["n"] != h.SIZE
        or report["reproduced"] != {"qualification": h.SIZE, "validation": 1536}
        or comparison["first"] + h.SIZE > TRAIN
        or start < START
        or start + h.OFFSET + h.SIZE > 2**31
    ):
        raise ValueError("Invalid hybrid champion, qualification or seed range")
    models, hybrid = registry.load(folder)
    selector = registry.restore(folder / "selector.pth", record["selector"])
    return (
        [net.to(device) for net in models],
        selector,
        e.a.Profile(**record["profile"]),
        hybrid.forecast.to(device),
        record["strategy"],
        [int(seed) for seed in report["history"]],
    )


def fit_attack(engine, inputs, family, first):
    models, player, profile, incumbent, plan, _ = inputs

    def simulate(seeds, factory):
        outcomes, _ = q.batch(
            engine,
            seeds,
            models,
            profile,
            [player],
            attacks.LIMIT,
            forecasts=incumbent,
            strategies=[plan],
            stream_factory=factory,
        )
        # The search reads column one. Target the hybrid, not its inner selector.
        return [[outcomes[s][0], outcomes[s][2]] for s in seeds]

    return attacks.train(family, first, simulate)


class Campaign(h.Campaign):
    def __init__(self, run, engine, inputs, forecast):
        models, player, profile, net, plan, _ = inputs
        super().__init__(run, engine, models, player, profile, forecast)
        self.incumbent = net, plan

    def play(self, seeds, plans, factory=q.Stream, limit=h.LIMIT):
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
            incumbent=self.incumbent,
        )

    def validation(self, start, veil, verify=False):
        ordinary = self.evaluate(start, 1024, PROFILES, verify=verify)
        attacked = self.evaluate(start + 2000, 512, PROFILES, veil, 2048, verify)
        a, b = [
            h.rank([c["results"] for c in cases], PROFILES)
            for cases in (ordinary, attacked)
        ]
        return {"ordinary": a, "veil": b, "strategy": h.select(a, b, PROFILES)}


# These profiles were developed before the independent panels, including
# targeted replay on five previously identified failures. The specialist
# can adjust both the forecast and the clearance cost under the mask.
HORIZON_PROFILES = (
    "H16,45,12,11,90,21@2200/H16,56,12,11,90,21",
    "H16,52,12,11,100,28@2700/H16,63,12,11,100,28",
    "H16,53,12,11,95,28@2400/H16,60,12,11,95,28",
    "H17,39,12,10,85,6@2500/H17,41,12,10,85,6",
    "H17,40,12,10,75,15@2600/H17,50,12,10,75,15",
    "H17,41,12,10,80,18@2300/H17,52,12,10,80,18",
    "H17,42,12,11,90,10@2400/H17,48,12,11,90,10",
    "H17,46,12,10,100,18@2200/H17,53,12,10,100,18",
    "H17,46,12,10,85,21@2500/H17,56,12,10,85,21",
    "H17,49,12,10,110,15@2900/H17,60,12,10,110,15",
)
PERSISTENT = (821008, 821009, 821010, 821011, 821012)


def select_horizon(clean, veil, profiles=HORIZON_PROFILES):
    """Prefer preserving short warnings and the 7,680-tick milestone."""
    baseline = clean["incumbent"]
    pool = [p for p in profiles if clean[p]["late"] <= baseline["late"]]
    long = [p for p in pool if clean[p]["clears"][3] >= baseline["clears"][3]]
    balanced = [p for p in long if veil[p]["late"] <= veil["incumbent"]["late"]]

    def merit(p):
        return (
            clean[p]["mean"] / baseline["mean"]
            + 0.1 * veil[p]["mean"] / veil["incumbent"]["mean"]
        )

    return max(balanced or long or pool or profiles, key=merit)


class HorizonCampaign(Campaign):
    workers = 3

    def validation(self, start, veil, verify=False):
        profiles = HORIZON_PROFILES
        ordinary = self.evaluate(start, 3072, profiles, verify=verify)
        attacked = self.evaluate(start + 8000, 1024, profiles, veil, 2048, verify)
        a, b = [
            h.rank([c["results"] for c in cases], profiles)
            for cases in (ordinary, attacked)
        ]
        # Reproduce the targeted cases before any ordinary qualification.
        # These outcomes stay out of the paired bootstrap and promotion gates.
        history, _ = self.play(PERSISTENT, profiles)
        targets = {
            name: [history[s][i]["ticks"] for s in PERSISTENT]
            for i, name in enumerate((*h.CONTROLS, *profiles))
        }
        return {
            "ordinary": a,
            "veil": b,
            "targeted": targets,
            "strategy": select_horizon(a, b),
        }


def stress(session, start, profiles, attacks_by_name, verify=False):
    result = {}
    for i, (name, factory) in enumerate(attacks_by_name.items()):
        first = start + 4000 + i * 2000
        cases = session.evaluate(first, 1024, profiles, factory, 2048, verify)
        rows = [c["results"] for c in cases]
        result[name] = dict(
            first=first,
            count=len(cases),
            pilots={
                k: h.summary(rows, j) for j, k in enumerate((*h.CONTROLS, "hybrid"))
            },
        )
    return result


def run_campaign(champion, output, start=START, resume=None, *, horizon=False):
    if horizon and (start < 1800001 or start + h.OFFSET + 50000 > 2**31):
        raise ValueError("Reserve a fresh 50,000-layout Horizon panel")
    size = 50000 if horizon else h.SIZE
    torch.set_num_threads(1)
    device = e.hardware.select_device("cuda")
    inputs = load_incumbent(champion, start, device)
    run = resume.resolve() if resume else e.lab.new_run(output)
    if run.is_relative_to(ROOT) or (resume and not (run / "settings.json").is_file()):
        raise ValueError("Use a private external campaign directory")
    print("Run", run, flush=True)
    fingerprint = e.lab.source_info(
        *sorted((ROOT / "scripts").glob("*.py")),
        *sorted((ROOT / "scripts").glob("*.rs")),
    )
    settings = h.previous.same(
        run,
        "settings",
        {
            "campaign": "horizon" if horizon else "relay",
            "champion": q.digest(champion / "champion.json"),
            "start": start,
            "count": size,
            "batch": h.BATCH,
            "device": e.hardware.describe(device),
            "python": fingerprint["python"],
            "numpy": q.np.__version__,
            "code": fingerprint["inputs_sha256"],
            "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        },
    )
    engine = q.compile_engine(run)
    adversaries = {
        name: e.cache(
            run, name, partial(fit_attack, engine, inputs, name, TRAIN + 100 * i)
        )
        for i, name in enumerate(("veil", "pincer"))
    }
    factories = {
        k: partial(attacks.Attack, family=k, params=v["params"])
        for k, v in adversaries.items()
    }

    def train():
        model, details = h.emergence.fit(
            inputs[3],
            TRAIN + 1000,
            adversaries["veil"]["params"],
            device,
            count=768,
            epochs=32,
        )
        path = run / "emergence.pth"
        torch.save(model.cpu().state_dict(), path)
        return {**details, "checkpoint": e.deep.replay.snapshot(path)}

    training = e.cache(run, "training", train)
    print("Training", training, flush=True)

    def fresh(source):
        forecast = h.previous.blackout.restore(
            run / "emergence.pth", training["checkpoint"]
        )
        campaign = HorizonCampaign if horizon else Campaign
        return campaign(run, engine, source, forecast.to(device))

    session = fresh(inputs)
    validation = session.validation(start, factories["veil"])
    frozen = h.previous.same(
        run,
        "frozen",
        {
            "settings": settings,
            "training": training["checkpoint"],
            "attacks": adversaries,
            **validation,
        },
    )
    strategy = frozen["strategy"]
    print("Frozen", strategy, flush=True)
    first = start + h.OFFSET
    cases = session.evaluate(first, size, [strategy])
    comparison = h.assess(cases, first, horizon=horizon)
    print("Scored", comparison, flush=True)
    challenges = stress(session, start, [strategy], factories)
    history, _ = session.play(inputs[-1], [strategy])
    reloaded = load_incumbent(champion, start, device)
    replay = fresh(reloaded)
    if replay.validation(start, factories["veil"], True) != validation:
        raise ValueError("Changed validation")
    if stress(replay, start, [strategy], factories, True) != challenges:
        raise ValueError("Changed stress outcomes")
    if replay.play(reloaded[-1], [strategy])[0] != history:
        raise ValueError("Changed historical replay")
    confirmed = replay.evaluate(first, size, [strategy], verify=True)
    if h.assess(confirmed, first, horizon=horizon) != comparison:
        raise ValueError("Changed independent comparison")
    witnesses = replay.clears(cases, first, strategy)
    h.previous.same(run, "long-flights", witnesses)
    report = {
        "settings": settings,
        "training": training,
        "generators": adversaries,
        "validation": validation,
        "stages": h.STAGES,
        "stress": challenges,
        "history": history,
        "comparison": comparison,
        "reproduced": {
            "validation": 4096 if horizon else 1536,
            "qualification": len(confirmed),
        },
        "verified_long_flights": len(witnesses),
        "long_flights_sha256": q.digest(run / "long-flights.json"),
    }
    data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
    path = run / "qualification.json"
    if path.exists():
        if path.is_symlink() or path.read_bytes() != data:
            raise ValueError("Refusing to change an existing qualification")
    else:
        with path.open("xb") as stream:
            stream.write(data)
    if comparison["promoted"]:
        h.register(run, champion, training, strategy)
    print(
        "Verified",
        path,
        "long flights",
        len(witnesses),
        "promoted",
        comparison["promoted"],
        flush=True,
    )
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--horizon",
        action="store_true",
        help="Use conditional forecasts and a 42-tick planning horizon",
    )
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    cli = parser.parse_args()
    default = 1800001 if cli.horizon else START
    run_campaign(
        cli.champion,
        cli.output,
        default if cli.seed is None else cli.seed,
        cli.resume,
        horizon=cli.horizon,
    )
