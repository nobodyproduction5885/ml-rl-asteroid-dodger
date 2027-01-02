"""Audit an Endurance campaign and generate its offline viewer."""

import argparse
import json
from bisect import bisect_left
from hashlib import sha256
from math import isclose
from pathlib import Path
from random import Random

PILOTS = ("safe", "incumbent", "hybrid")
STAGES = (960, 1920, 3840, 7680, 15360, 30720)
SIZE = 25000
STRESS_SIZE = 1024
HORIZON_SIZE = 50000
PERSISTENT = (821008, 821009, 821010, 821011, 821012)
ROOT = Path(__file__).resolve().parents[2]


def read_record(path):
    record = json.loads(path.read_bytes())
    if sha256(record["payload"].encode()).hexdigest() != record["sha256"]:
        raise ValueError("Record checksum mismatch")
    return json.loads(record["payload"])


def scene(flight):
    """Rebuild seeded spawns, checking every move and the first impact."""
    rng = Random(flight["seed"])
    events = []

    def spawn(t, i):
        x, y, vy = rng.randint(12, 428), rng.randint(-320, -12), rng.randint(7, 15)
        vx = rng.choice((-4, -3, -2, -1, 1, 2, 3, 4))
        events.append([t, i, x, y, vx, vy])
        return x, y, vx, vy

    rocks = [spawn(0, i) for i in range(12)]
    last = 39
    if len(flight["path"]) != flight["ticks"]:
        raise ValueError("Truncated lane sequence")
    for t, lane in enumerate(flight["path"], 1):
        if not 0 <= lane < 79 or abs(lane - last) > 1:
            raise ValueError("Invalid lane change")
        last = lane
        hit = False
        for i, (x, y, vx, vy) in enumerate(rocks):
            x += vx
            y += vy
            if not 12 <= x <= 428:
                x = 428 - abs((x - 12) % 832 - 416)
                vx = -vx
            rocks[i] = spawn(t, i) if y > 332 else (x, y, vx, vy)
            hit |= 258 < y < 298 and lane * 5 < x < lane * 5 + 50
        if hit != (flight["collision"] and t == flight["ticks"]):
            raise ValueError("Unexpected collision geometry")
    return events


def batches(run, first, n, block):
    for off in range(0, n, block):
        start = first + off
        cases = read_record(run / f"batch-{start}.json")
        if [c["seed"] for c in cases] != list(
            range(start, min(start + block, first + n))
        ):
            raise ValueError("Batch seed mismatch")
        yield from cases


def warning_windows(cases, counts):
    """Group impacts by their last tick. Include the impact tick as exposure."""
    counts.update({p: [[0, 0] for _ in STAGES] for p in PILOTS[1:]})
    for case in cases:
        for key, result in zip(PILOTS[1:], case["results"][1:], strict=True):
            end = result["ticks"]
            start = 0
            for stop, bucket in zip(STAGES, counts[key], strict=True):
                bucket[1] += min(stop, end) - start
                if end <= stop:
                    bucket[0] += int(0 < result["warning"] <= 8)
                    break
                start = stop
        yield case


def audit_scores(cases, report):
    """Recount ordinary outcomes without requiring a model or a GPU."""
    score = report["comparison"]
    n = score["n"]
    lengths = {pilot: [] for pilot in PILOTS}
    late = dict.fromkeys(PILOTS, 0)
    crashes = dict.fromkeys(PILOTS, 0)
    expected = {}
    wins = losses = delegated = 0
    old_only = new_only = 0
    for case in cases:
        for pilot, row, digest in zip(
            PILOTS, case["results"], case["paths"], strict=True
        ):
            ticks = row["ticks"]
            if (
                not 0 < ticks <= STAGES[-1]
                or not 0 <= row["warning"] <= ticks
                or row["collision"] != bool(row["warning"])
                or (not row["collision"] and ticks != STAGES[-1])
            ):
                raise ValueError("Invalid flight")
            crashes[pilot] += int(row["collision"])
            late[pilot] += int(0 < row["warning"] <= 8)
            survived = ticks - int(row["collision"])
            lengths[pilot].append(survived)
            if survived >= STAGES[-2]:
                expected[case["seed"], pilot] = (ticks, row["collision"], digest)
        _, old, new = case["results"]
        old_late = 0 < old["warning"] <= 8
        new_late = 0 < new["warning"] <= 8
        old_only += old_late and not new_late
        new_only += new_late and not old_late
        wins += int(new["ticks"] > old["ticks"])
        losses += int(new["ticks"] < old["ticks"])
        if not 0 <= new["incumbent_steps"] <= new["ticks"]:
            raise ValueError("Invalid delegation count")
        delegated += new["incumbent_steps"]

    curves = {}
    for pilot, values in lengths.items():
        values.sort()
        actual = score[pilot]
        total = sum(values) + crashes[pilot]
        if (
            len(values) != n
            or actual["mean"] != total / n
            or actual["late"] != late[pilot]
            or actual["crashes"] != crashes[pilot]
            or actual["clears"] != [n - bisect_left(values, t) for t in STAGES]
        ):
            raise ValueError(f"Qualification totals changed for {pilot}")
        curves[pilot] = [
            n - bisect_left(values, t) for t in range(0, STAGES[-1] + 1, 60)
        ]

    if report.get("settings", {}).get("campaign") == "horizon":
        if (old_only, new_only) != (
            score["late_only_incumbent"],
            score["late_only_hybrid"],
        ):
            raise ValueError("Inconsistent paired warning counts")
    old, new = score["incumbent"], score["hybrid"]
    gates = {
        "supported": score["interval"][0] > 0,
        "lift": new["mean"] > 1.05 * old["mean"],
        "milestones": all(a >= b for a, b in zip(new["clears"], old["clears"])),
        "short_warning": new["late"] <= old["late"],
    }
    if (
        (wins, losses, n - wins - losses)
        != (score["wins"], score["losses"], score["ties"])
        or new["incumbent_steps"] != delegated
        or new["total_steps"] != sum(lengths["hybrid"]) + crashes["hybrid"]
        or not isclose(score["mean_delta"], new["mean"] - old["mean"], abs_tol=1e-10)
        or gates != score["gates"]
        or score["promoted"] != all(gates.values())
    ):
        raise ValueError("Inconsistent comparison")
    return expected, curves


def check_bundle(run, report, report_digest):
    """Distinguish a successful evaluation from a completed local export."""
    folder = run / "endurance-champion"
    if folder.is_symlink():
        raise ValueError("Unexpected linked champion")
    if not report["comparison"]["promoted"]:
        if folder.exists():
            raise ValueError("Unexpected champion for unsuccessful run")
        return
    manifest = json.loads((folder / "champion.json").read_bytes())
    campaign = report["settings"].get("campaign")
    relay = campaign in ("relay", "horizon")
    if (
        manifest["schema"] != (5 if campaign == "horizon" else 4 if relay else 3)
        or (relay and not manifest.get("incumbent_strategy"))
        or manifest["qualification_sha256"] != report_digest
        or manifest["previous"] != report["settings"]["champion"]
        or manifest["strategy"] != report["validation"]["strategy"]
        or manifest["decision"]["champion"] != "hybrid"
        or manifest["decision"]["gates"] != report["comparison"]["gates"]
        or manifest["forecast"] != report["training"]["checkpoint"]
        or len(manifest["risk"]) != 2
    ):
        raise ValueError("Mismatched champion bundle")
    records = {
        "risk-1": manifest["risk"][0],
        "risk-2": manifest["risk"][1],
        "selector": manifest["selector"],
        "emergence": manifest["forecast"],
    }
    if relay:
        records["incumbent"] = manifest["incumbent"]
    for name, record in records.items():
        path = folder / (name + ".pth")
        if (
            path.is_symlink()
            or sha256(path.read_bytes()).hexdigest() != record["sha256"]
        ):
            raise ValueError(f"Changed {name} weights")


def check_relay(run, report, frozen):
    settings = report["settings"]
    generators = {k: read_record(run / f"{k}.json") for k in ("veil", "pincer")}
    if (
        report["generators"] != generators
        or frozen["attacks"] != generators
        or read_record(run / "training.json") != report["training"]
        or any(frozen[k] != report["validation"][k] for k in ("ordinary", "veil"))
    ):
        raise ValueError("Relay training or validation changed")
    for i, family in enumerate(generators):
        first = settings["start"] + 4000 + i * 2000
        attack = report["stress"][family]
        if (attack["first"], attack["count"]) != (first, STRESS_SIZE):
            raise ValueError("Invalid attack panel")
        cases = list(batches(run, first, STRESS_SIZE, settings["batch"]))
        for j, pilot in enumerate(PILOTS):
            rows = [c["results"][j] for c in cases]
            totals = attack["pilots"][pilot]
            if (
                totals["mean"] != sum(r["ticks"] for r in rows) / STRESS_SIZE
                or totals["late"] != sum(0 < r["warning"] <= 8 for r in rows)
                or totals["crashes"] != sum(r["collision"] for r in rows)
            ):
                raise ValueError("Attack totals changed")


def targeted(report, frozen):
    """Cross-check the five development flights against the frozen comparison."""
    validation = report["validation"]
    strategy = validation["strategy"]
    if frozen["targeted"] != validation["targeted"]:
        raise ValueError("Changed targeted results")
    records = []
    for i, seed in enumerate(PERSISTENT):
        _, old, new = report["history"][str(seed)]
        pair = [old["ticks"], new["ticks"]]
        if pair != [frozen["targeted"][key][i] for key in ("incumbent", strategy)]:
            raise ValueError("Changed historical flight")
        records.append([seed, *pair])
    return records


def load(run):
    raw = (run / "qualification.json").read_bytes()
    report = json.loads(raw)
    settings = read_record(run / "settings.json")
    frozen = read_record(run / "frozen.json")
    result = report["comparison"]
    horizon = settings.get("campaign") == "horizon"
    n, first, block = result["n"], result["first"], settings["batch"]
    if (
        settings != report["settings"]
        or settings["count"] != n
        or n != (HORIZON_SIZE if horizon else SIZE)
        or (horizon and settings["start"] < 1800001)
        or block != 64
        or first != settings["start"] + 100000
        or report["reproduced"]
        != {"validation": 4096 if horizon else 1536, "qualification": n}
        or tuple(report["stages"]) != STAGES
        or frozen["settings"] != settings
        or frozen["training"] != report["training"]["checkpoint"]
        or frozen["strategy"] != report["validation"]["strategy"]
    ):
        raise ValueError("Incomplete qualification")
    check_bundle(run, report, sha256(raw).hexdigest())
    if horizon or settings.get("campaign") == "relay":
        check_relay(run, report, frozen)
    long_path = run / "long-flights.json"
    if sha256(long_path.read_bytes()).hexdigest() != report["long_flights_sha256"]:
        raise ValueError("Changed long-flight record")
    flights = read_record(long_path)
    cases = batches(run, first, n, block)
    if horizon:
        counts = {}
        cases = warning_windows(cases, counts)
    expected, curves = audit_scores(cases, report)
    for f in flights:
        if expected.pop((f["seed"], f["pilot"]), None) != (
            f["ticks"],
            f["collision"],
            sha256(bytes(f["path"])).hexdigest(),
        ):
            raise ValueError("Flight differs from qualification")
        f["events"] = scene(f)
    if expected or len(flights) != report["verified_long_flights"]:
        raise ValueError("Long flights missing")
    flights.sort(key=lambda f: -f["ticks"])
    data = {
        "flights": flights,
        "comparison": result,
        "stages": STAGES,
        "curves": curves,
        "attacks": report["stress"],
        "strategy": report["validation"]["strategy"],
    }
    if horizon:
        data["targeted"] = targeted(report, frozen)
        data["windows"] = counts
    elif settings.get("campaign") == "relay":
        data["relay"] = True
    return data


def render(run):
    run = run.resolve()
    if run.is_relative_to(ROOT):
        raise ValueError("Keep generated reviews outside the checkout")
    audited = load(run)
    data = json.dumps(audited, allow_nan=False, separators=(",", ":")).replace(
        "<", "\\u003c"
    )
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    if "targeted" in audited:
        pilot, base = "Horizon", "Hybrid"
    elif audited.get("relay"):
        pilot, base = "Relay", "Hybrid"
    else:
        pilot, base = "Hybrid", "Selector"
    # Strip optional sections before substituting data. Older reports must
    # stay byte-identical so their read-only reproduction check still works.
    while "__HORIZON__" in template:
        prefix, _, tail = template.partition("__HORIZON__")
        special, _, tail = tail.partition("__OTHER__")
        original, _, suffix = tail.partition("__END__")
        template = prefix + (special if "targeted" in audited else original) + suffix
    for key, name in (("PILOT", pilot), ("BASE", base)):
        template = template.replace(f"__{key}__", name).replace(
            f"__{key}_LOWER__", name.lower()
        )
    output = run / f"{pilot}-Endurance.html"
    page = template.replace("__CAMPAIGN__", data).encode()
    if output.is_symlink() or output.exists() and output.read_bytes() != page:
        raise ValueError("Existing review differs")
    if not output.exists():
        with output.open("xb") as stream:
            stream.write(page)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    directory = parser.parse_args().run
    output = render(directory)
    report = json.loads((directory / "qualification.json").read_bytes())
    print(json.dumps(report["comparison"], indent=2))
    print("Verified long flights", report["verified_long_flights"])
    print(output)
