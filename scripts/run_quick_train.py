"""Convenience script for quick CPU-only DQN training sessions."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Ensure repository root is on sys.path so we can import src package
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.asteroid_game.dqn_model import DQNAgent
from src.asteroid_game.env import AsteroidDodgerEnv


def main(episodes: int = 50, asteroids: int = 3) -> None:
    """Train a single-agent DQN for a handful of episodes."""

    env = AsteroidDodgerEnv(num_asteroids=asteroids)
    agent = DQNAgent(
        env,
        num_episodes=episodes,
        batch_size=16,
        replay_buffer_capacity=5000,
        target_update=5,
    )
    agent.train()
    print("Training complete. Best reward:", agent.best_reward)
    if os.path.exists("best_dqn_model.pth"):
        print("Best model saved to best_dqn_model.pth")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=50)
    parser.add_argument("--asteroids", type=int, default=3)
    args = parser.parse_args()
    main(episodes=args.episodes, asteroids=args.asteroids)
