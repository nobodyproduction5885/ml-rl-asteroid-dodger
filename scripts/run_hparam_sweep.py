"""Preview or execute adversarial training sweeps defined in configuration files."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path
from typing import Iterable, List, Mapping

# Ensure repository root is importable when executing as a script
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asteroid_game.sweeps import HyperparameterRun, load_hyperparameter_sweep

_TRAIN_ARGUMENTS: set[str] | None = None


def _load_train_agents():
    from src.asteroid_game.adver_dqn_asteroid_game import train_agents

    return train_agents


def _train_argument_names() -> set[str]:
    global _TRAIN_ARGUMENTS
    if _TRAIN_ARGUMENTS is None:
        _TRAIN_ARGUMENTS = set(inspect.signature(_load_train_agents()).parameters)
    return _TRAIN_ARGUMENTS


def _format_parameters(parameters: Mapping[str, object]) -> str:
    return " ".join(f"{key}={value}" for key, value in sorted(parameters.items()))


def _filter_train_kwargs(parameters: Mapping[str, object]) -> dict:
    allowed = _train_argument_names()
    return {key: value for key, value in parameters.items() if key in allowed}


def _print_runs(runs: Iterable[HyperparameterRun]) -> None:
    for run in runs:
        formatted = _format_parameters(run.parameters)
        print(f"[{run.run_id}] {formatted}")


def _runs_to_json(runs: Iterable[HyperparameterRun]) -> str:
    payload = [
        {
            "run_id": run.run_id,
            "parameters": dict(run.parameters),
            "metadata": dict(run.metadata),
        }
        for run in runs
    ]
    return json.dumps(payload, indent=2, sort_keys=True)


def execute_runs(runs: Iterable[HyperparameterRun]) -> None:
    train_fn = _load_train_agents()
    for run in runs:
        kwargs = _filter_train_kwargs(run.parameters)
        print(f"[RUN] {run.run_id}: starting training with {kwargs}")
        train_fn(**kwargs)


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config", type=Path, help="Path to the sweep configuration file (JSON or YAML)."
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute training for each generated run instead of only printing the plan.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Process only the first N runs from the sweep definition.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the run plan as JSON instead of human-readable lines.",
    )
    args = parser.parse_args(argv)

    sweep = load_hyperparameter_sweep(args.config)
    runs = list(sweep.iter_runs())
    if args.limit is not None:
        runs = runs[: args.limit]
    if not runs:
        parser.error("Sweep configuration produced no runs.")

    if args.json:
        print(_runs_to_json(runs))
    else:
        _print_runs(runs)

    if args.run:
        execute_runs(runs)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
