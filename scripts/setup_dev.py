"""Bootstrap script for configuring a development workstation."""

from __future__ import annotations

import subprocess
import sys


def run_command(cmd: str, check: bool = True):
    """Run a shell command and optionally exit on failure."""

    print(f"Running: {cmd}")
    try:
        result = subprocess.run(
            cmd, shell=True, check=check, capture_output=True, text=True
        )
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as exc:
        print(f"Error running command: {exc}")
        if exc.stderr:
            print(f"Error output: {exc.stderr}")
        if check:
            sys.exit(1)
        return exc


def main() -> None:
    """Set up the development environment by installing deps and running tests."""

    print("Setting up Adversarial Asteroid Dodger development environment...")

    conda_env = subprocess.run(
        "conda info --envs | grep '*'", shell=True, capture_output=True, text=True
    )

    if "asteroid-dodger" not in conda_env.stdout:
        print("⚠️  You should activate the asteroid-dodger conda environment first:")
        print("   conda activate asteroid-dodger")
        print(
            "   Or create it with: conda env create -f environment.yml -n asteroid-dodger"
        )
        return

    print("\n📦 Installing development dependencies...")
    run_command("pip install -e .[dev]")

    print("\n🔧 Setting up pre-commit hooks...")
    run_command("pip install pre-commit")
    run_command("pre-commit install")

    print("\n🧪 Running tests to verify setup...")
    result = run_command("python -m pytest -v", check=False)

    if result.returncode == 0:
        print("\n✅ Development environment setup complete!")
        print("\nNext steps:")
        print("  • Train agents: python run.py train --episodes 500")
        print("  • Play game: python run.py play")
        print("  • Inspect env: python run.py inspect")
        print("  • Run tests: python -m pytest")
        print("  • See CONTRIBUTING.md for development guidelines")
    else:
        print("\n❌ Tests failed. Please check the output above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
