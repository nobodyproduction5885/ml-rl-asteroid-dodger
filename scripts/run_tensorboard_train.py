"""Train the single-agent DQN while logging metrics to TensorBoard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter

# Add repository root to import path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asteroid_game.dqn_model import DQNAgent
from src.asteroid_game.env import AsteroidDodgerEnv


def main(episodes: int = 200, asteroids: int = 3, logdir: str = "runs/exp") -> None:
    """Train an agent and log losses/rewards to ``logdir``."""

    writer = SummaryWriter(logdir)
    env = AsteroidDodgerEnv(num_asteroids=asteroids)
    agent = DQNAgent(
        env,
        num_episodes=episodes,
        batch_size=32,
        replay_buffer_capacity=10000,
        target_update=10,
        writer=writer,
    )
    agent.train()
    writer.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--asteroids", type=int, default=3)
    parser.add_argument("--logdir", type=str, default="runs/exp")
    args = parser.parse_args()
    main(episodes=args.episodes, asteroids=args.asteroids, logdir=args.logdir)
