"""Batch evaluation utility for adversarial checkpoint pairs.

The script keeps imports lazy so it can be executed from documentation builds
and minimal environments. When PyTorch checkpoints are unavailable the script
falls back to random agents so regression tests still exercise the control
flow.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

# Ensure repo root on path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.asteroid_game.adver_dqn_asteroid_game import (
    MultiBallAdversarialAsteroidDodgerEnv,
)
from src.asteroid_game.agents import RandomAgent
from src.asteroid_game.vector_runner import SynchronousVectorEnv


def run_eval(
    player_path: Optional[str],
    adversary_path: Optional[str],
    num_envs: int = 4,
    episodes: int = 10,
) -> None:
    """Evaluate checkpoint pairs headlessly across ``num_envs`` parallel runs.

    Parameters
    ----------
    player_path, adversary_path:
        Optional filesystem paths to the saved PyTorch checkpoints.
    num_envs:
        Number of synchronised environments spun up for the evaluation loop.
    episodes:
        Number of complete episodes to run across the vectorised runner.
    """

    try:
        from src.asteroid_game.agents import TorchDQNAgent
        from src.asteroid_game.dqn_model import DQN as DQNModel

        player_agent = TorchDQNAgent(DQNModel, input_dim=1 + 2 * 3, output_dim=3)
        adversary_agent = TorchDQNAgent(DQNModel, input_dim=1 + 2 * 3, output_dim=3)
        if player_path:
            player_agent.load(player_path)
        if adversary_path:
            adversary_agent.load(adversary_path)
    except Exception:
        print("Torch not available or failed to load. Using random agents.")
        player_agent = RandomAgent()
        adversary_agent = RandomAgent()

    env_cls = MultiBallAdversarialAsteroidDodgerEnv
    runner = SynchronousVectorEnv(
        env_cls, num_envs=num_envs, multi_agent=True, num_balls=3
    )

    stats = []
    for ep in range(episodes):
        obs = runner.reset()
        dones = [False] * num_envs
        episode_rewards = [0 for _ in range(num_envs)]
        while not all(dones):
            p_actions = [player_agent.select_action(o) for o in obs]
            a_actions = [adversary_agent.select_action(o) for o in obs]
            obs, rewards, dones, infos = runner.step(p_actions, a_actions)
            # rewards is array of tuples (player, adversary)
            for i, r in enumerate(rewards):
                if r is None:
                    continue
                p_r, a_r = r
                episode_rewards[i] += p_r
                # TODO[P2][4h] - Record adversary rewards to inspect exploitability gaps.
        stats.append(sum(episode_rewards) / len(episode_rewards))
        print(f"Episode {ep} avg reward: {stats[-1]}")
    print(f"Overall avg over {episodes} episodes: {sum(stats)/len(stats)}")


def main() -> None:
    """Parse CLI arguments and dispatch to :func:`run_eval`."""

    parser = argparse.ArgumentParser()
    parser.add_argument("--player", type=str, default=None)
    parser.add_argument("--adversary", type=str, default=None)
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=10)
    args = parser.parse_args()
    run_eval(
        args.player, args.adversary, num_envs=args.num_envs, episodes=args.episodes
    )


if __name__ == "__main__":
    main()
