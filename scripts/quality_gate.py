#!/usr/bin/env python3
"""Composite quality gate running formatting, linting, types, tests, and audits."""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import List, Sequence

PYTORCH_CPU_INDEX = "https://download.pytorch.org/whl/cpu"


@dataclass(slots=True)
class Command:
    name: str
    argv: Sequence[str]
    optional: bool = False


COMMANDS: List[Command] = [
    Command(
        "compileall",
        [
            sys.executable,
            "-m",
            "compileall",
            "src",
            "tests",
            "scripts",
            "examples",
        ],
    ),
    Command("black", [sys.executable, "-m", "black", "--check", "."]),
    Command("isort", [sys.executable, "-m", "isort", "--check-only", "."]),
    Command("flake8", [sys.executable, "-m", "flake8", "src", "tests"]),
    Command("mypy", [sys.executable, "-m", "mypy"]),
    Command(
        "pytest",
        [
            sys.executable,
            "-m",
            "pytest",
            "--cov=src",
            "--cov-report=term-missing",
            "--cov-report=xml",
            "--cov-fail-under=85",
        ],
    ),
    Command(
        "pip-audit",
        [
            sys.executable,
            "-m",
            "pip_audit",
            "--vulnerability-service",
            "osv",
            "--strict",
            "--extra-index-url",
            PYTORCH_CPU_INDEX,
            "-r",
            "requirements.txt",
        ],
        optional=True,
    ),
]


def run(command: Command, *, dry_run: bool, strict: bool) -> None:
    executable = command.argv[0]
    binary = (
        shutil.which(executable) if executable != sys.executable else sys.executable
    )
    if binary is None and command.optional and not strict:
        print(f"[quality-gate] skipping {command.name} (executable not found)")
        return
    if binary is None:
        raise SystemExit(f"Required command '{executable}' is not available on PATH.")
    if command.optional and "-m" in command.argv:
        try:
            module_index = command.argv.index("-m") + 1
            module_name = command.argv[module_index]
        except (ValueError, IndexError):
            module_name = ""
        if module_name and importlib.util.find_spec(module_name) is None and not strict:
            print(
                f"[quality-gate] skipping {command.name} (module '{module_name}' not installed)"
            )
            return
    if dry_run:
        print(f"[quality-gate] dry-run: {' '.join(command.argv)}")
        return
    print(f"[quality-gate] running: {' '.join(command.argv)}")
    result = subprocess.run(command.argv, check=False)
    if result.returncode != 0:
        raise SystemExit(result.returncode)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run", action="store_true", help="Print commands without executing them."
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail when optional tooling is missing (e.g., pip-audit).",
    )
    args = parser.parse_args(argv)

    for command in COMMANDS:
        run(command, dry_run=args.dry_run, strict=args.strict)
    return 0


if __name__ == "__main__":  # pragma: no cover - entry point
    raise SystemExit(main())
