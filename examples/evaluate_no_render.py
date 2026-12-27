"""Evaluate a trained player checkpoint without rendering.

Usage
-----
``python examples/evaluate_no_render.py --checkpoint path/to/checkpoint.pth --episodes 5``
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Optional

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    from src.asteroid_game import mini_numpy as np

# Ensure repo root in sys.path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(
    checkpoint: Optional[str] = None, episodes: int = 5, num_asteroids: int = 3
) -> None:
    """Evaluate a saved player model headlessly for ``episodes`` episodes."""

    from src.asteroid_game.env import AsteroidDodgerEnv

    env = AsteroidDodgerEnv(num_asteroids=num_asteroids)

    # Attempt to load a torch model; fallback to random action policy if torch not available
    try:
        import torch

        from src.asteroid_game.dqn_model import DQN

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = DQN(1 + 2 * num_asteroids, 3).to(device)
        if checkpoint and os.path.exists(checkpoint):
            model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.eval()
        use_model = True
    except Exception:
        print("PyTorch not available or failed to load model — using random policy.")
        model = None
        use_model = False

    for ep in range(episodes):
        state = env.reset()
        done = False
        total_reward = 0
        while not done:
            if use_model and model is not None:
                import torch

                s = torch.as_tensor(
                    state, dtype=torch.float32, device=device
                ).unsqueeze(0)
                with torch.no_grad():
                    action = int(model(s).argmax(1).item())
            else:
                action = int(np.random.randint(0, 3))
            state, reward, done, _ = env.step(action)
            total_reward += reward
        print(f"Episode {ep}: Reward={total_reward}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=5)
    args = parser.parse_args()
    main(checkpoint=args.checkpoint, episodes=args.episodes)
