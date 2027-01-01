"""Train CPU DQNs, reload their final weights and compare on unseen flights."""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import dodge_lab as lab  # noqa: E402
from src.asteroid_game.dqn_model import DQN, DQNAgent  # noqa: E402
from src.asteroid_game.env import AsteroidDodgerEnv  # noqa: E402

PREVIOUS = lab.Policy(18, 12)
CHALLENGER = lab.Policy(24, 12)


class GreedyDQN:
    def __init__(self, model: DQN):
        self.model = model.eval()

    @torch.inference_mode()
    def act(self, env: AsteroidDodgerEnv) -> int:
        state = torch.from_numpy(env.get_state()).unsqueeze(0)
        return int(self.model(state).argmax(1).item())


def train(level: str, seed: int, episodes: int, run: Path) -> tuple[GreedyDQN, dict]:
    count, speed = lab.LEVELS[level]
    env = AsteroidDodgerEnv(
        **lab.ARENA, num_asteroids=count, asteroid_speed=speed, seed=seed
    )
    # The existing trainer saves the top exploratory episode. Evaluate only
    # the final weights at a fixed budget, never select on test performance.
    with TemporaryDirectory(dir=run) as tmp:
        agent = DQNAgent(
            env,
            seed=seed,
            device="cpu",
            num_episodes=episodes,
            epsilon_decay=max(1, episodes / 3),
            max_grad_norm=10.0,
            save_path=str(Path(tmp) / "exploratory.pth"),
        )
        agent.train()
    if not agent.updates:
        raise RuntimeError("No gradient updates completed")
    path = run / f"{level}.pth"
    torch.save(agent.policy_net.state_dict(), path)
    model = DQN(agent.input_dim, agent.output_dim)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    for original, loaded in zip(
        agent.policy_net.parameters(), model.parameters(), strict=True
    ):
        if not torch.isfinite(loaded).all() or not torch.equal(original, loaded):
            raise RuntimeError("Final network failed checkpoint verification")
    return GreedyDQN(model), dict(
        seed=seed,
        episodes=episodes,
        steps=agent.total_env_steps,
        updates=agent.updates,
        rewards=agent.episode_rewards,
        file=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def compare(parent: Path, seed: int, size: int, episodes: int) -> Path:
    if not (0 <= seed <= 2**31 and 1 <= size <= 50 and 2 <= episodes <= 200):
        raise ValueError("Use seed 0..2147483648, size 1..50 and episodes 2..200")
    run = lab.new_run(parent)
    print("Run directory", run, flush=True)
    training = {}
    cases = []
    first_test = seed + len(lab.LEVELS)
    holdout = list(range(first_test, first_test + size))
    for index, level in enumerate(lab.LEVELS):
        print("Training", level, flush=True)
        network, training[level] = train(level, seed + index, episodes, run)
        players = dict(random=None, baseline=PREVIOUS, selected=CHALLENGER, dqn=network)
        for trial in holdout:
            results = {
                name: lab.play(level, trial, policy, record=name != "random")
                for name, policy in players.items()
            }
            cases.append(dict(level=level, seed=trial, results=results))
    scores = {
        name: lab.summary([case["results"][name] for case in cases])
        for name in cases[0]["results"]
    }
    data = dict(
        schema=2,
        arena=lab.ARENA,
        levels=lab.LEVELS,
        training=training,
        holdout=holdout,
        baseline=asdict(PREVIOUS),
        challenger=asdict(CHALLENGER),
        cases=cases,
        scores=scores,
        source=dict(
            **lab.source_info(Path(__file__)),
            torch=torch.__version__,
            numpy=np.__version__,
            device="cpu",
            threads=torch.get_num_threads(),
        ),
    )
    lab.save_review(data, run)
    for name, score in scores.items():
        print(name, score)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=int, default=32, help="Per difficulty")
    parser.add_argument("--seed", type=int, default=45001)
    parser.add_argument(
        "--size", type=int, default=24, help="Test seeds per difficulty"
    )
    parser.add_argument("--output", type=Path, default=ROOT.parent / "dodge-reviews")
    args = parser.parse_args()
    for test in ("test_dodge_lab.py", "test_compare_dqn.py"):
        subprocess.run(
            [sys.executable, "-I", "-B", str(ROOT / "tests" / test)],
            check=True,
            cwd=ROOT,
        )
    torch.set_num_threads(1)
    run = compare(args.output, args.seed, args.size, args.episodes)
    print(run / "review.html")


if __name__ == "__main__":
    main()
