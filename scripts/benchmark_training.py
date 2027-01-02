"""Compare CPU and NVIDIA recurrent training on identical headless flights."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import memory_lab as memory  # noqa: E402


def benchmark(seed):
    hardware = memory.hardware
    gpu = hardware.select_device("cuda")
    rows = memory.collect(seed, 48)
    times = {"cpu": [], "cuda": []}
    final = {}
    rounds = []
    # Reverse the order on the second pass to reduce timing bias.
    for name in ("cuda", "cpu", "cpu", "cuda"):
        device = gpu if name == "cuda" else torch.device("cpu")
        torch.manual_seed(seed)
        model = memory.Memory().to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.008)
        epochs = []
        for epoch in range(3):
            meter = hardware.TrainingMeter(model, device)
            memory.train(model, rows, optimizer)
            result = meter.finish(model)
            epochs.append(result)
            if epoch:
                times[name].append(result["seconds"])
        weights = {k: p.detach().cpu() for k, p in model.named_parameters()}
        if name in final and any(
            not torch.equal(v, final[name][k]) for k, v in weights.items()
        ):
            raise ValueError(f"Seeded {name} training did not reproduce")
        final[name] = weights
        rounds.append(epochs)
    return dict(
        seed=seed,
        frames=sum(len(x) for x, _ in rows),
        rounds=rounds,
        repeat_exact=True,
        max_parameter_difference=max(
            (v - final["cpu"][k]).abs().max().item() for k, v in final["cuda"].items()
        ),
        median_warm_seconds={k: median(v) for k, v in times.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=810001)
    torch.set_num_threads(1)
    print(json.dumps(benchmark(parser.parse_args().seed), allow_nan=False, indent=2))
