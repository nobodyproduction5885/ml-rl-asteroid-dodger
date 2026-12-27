"""Headless evaluation helper for comparing player/adversary checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

# Ensure repo root in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from src.asteroid_game.zoo import find_pairs
except ImportError:  # pragma: no cover - fallback for documentation builds

    def find_pairs() -> List[Tuple[Optional[str], Optional[str]]]:
        """Return checkpoint pairs from ``checkpoints/`` when the zoo is absent."""

        checkpoints_dir = Path("checkpoints")
        if not checkpoints_dir.exists():
            return []
        return []


from src.asteroid_game.adver_dqn_asteroid_game import (
    MultiBallAdversarialAsteroidDodgerEnv,
)
from src.asteroid_game.agents import RandomAgent, TorchDQNAgent


def main(epoch: Optional[int] = None) -> None:
    """Evaluate the most recent checkpoint pair or a specific epoch."""

    pairs = find_pairs()
    if not pairs:
        print("No pairs found in checkpoints/ directory.")
        return
    selected = None
    if epoch is not None:
        for p in pairs:
            if p[0] and f"ep{epoch}" in p[0]:
                selected = p
                break
    if selected is None:
        selected = pairs[-1]
    player_ckpt, adversary_ckpt = selected
    print(f"Selected pair:\n Player: {player_ckpt}\n Adversary: {adversary_ckpt}")

    # Attempt to build TorchDQNAgent if torch is available
    try:
        from src.asteroid_game.dqn_model import DQN

        player_agent = TorchDQNAgent(DQN, input_dim=1 + 2 * 3, output_dim=3)
        adversary_agent = TorchDQNAgent(DQN, input_dim=1 + 2 * 3, output_dim=3)
        if player_ckpt:
            player_agent.load(player_ckpt)
        if adversary_ckpt:
            adversary_agent.load(adversary_ckpt)
        print("Loaded Torch agents")
    except Exception:
        print("Torch not available or failed to load — using random agents")
        player_agent = RandomAgent()
        adversary_agent = RandomAgent()

    # Simple headless evaluation (one episode)
    env = MultiBallAdversarialAsteroidDodgerEnv(num_balls=3)
    state = env.reset()
    done = False
    while not done:
        p_action = player_agent.select_action(state)
        a_action = adversary_agent.select_action(state)
        state, (p_reward, a_reward), done, _ = env.step(p_action, a_action)
    print("Episode done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epoch", type=int, default=None)
    args = parser.parse_args()
    main(epoch=args.epoch)
