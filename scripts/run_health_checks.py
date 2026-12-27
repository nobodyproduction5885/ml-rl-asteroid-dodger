#!/usr/bin/env python3
"""Utility script exposing readiness and liveness probes for automation."""

from __future__ import annotations

import argparse
import json
from typing import Any, Dict

from src.asteroid_game import composite_probe, liveness_probe, readiness_probe


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-timesteps", type=int, default=200, help="Override environment timesteps."
    )
    parser.add_argument(
        "--num-asteroids",
        type=int,
        default=3,
        help="Override asteroid count for probes.",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=3,
        help="How many steps to execute for the liveness probe.",
    )
    parser.add_argument("--output", help="Optional file path to persist JSON results.")
    args = parser.parse_args(argv)

    config: Dict[str, Any] = {
        "max_timesteps": args.max_timesteps,
        "num_asteroids": args.num_asteroids,
    }
    status = composite_probe(
        readiness=lambda: readiness_probe(**config),
        liveness=lambda: liveness_probe(steps=args.steps, **config),
    )

    payload = status.to_mapping()
    output = json.dumps(payload, indent=2, sort_keys=True)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(output)
    print(output)
    return 0 if status.healthy else 1


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
