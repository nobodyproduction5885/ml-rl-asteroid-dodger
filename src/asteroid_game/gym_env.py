"""Optional OpenAI Gym interface for :mod:`src.asteroid_game.env`."""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    from . import mini_numpy as np

try:  # pragma: no cover - gym is optional in CI
    import gym
    from gym import spaces

    GYM_AVAILABLE = True
except Exception:  # pragma: no cover - executed when gym is missing
    GYM_AVAILABLE = False

from .env import AsteroidDodgerEnv

if GYM_AVAILABLE:  # pragma: no cover - requires optional dependency

    class GymAsteroidDodgerEnv(gym.Env):
        """Expose :class:`AsteroidDodgerEnv` through the Gym API."""

        metadata = {"render.modes": ["human"]}

        def __init__(self, num_asteroids: int = 3):
            super().__init__()
            self.num_asteroids = num_asteroids
            self.env = AsteroidDodgerEnv(num_asteroids=num_asteroids)
            obs_dim = 1 + 2 * num_asteroids
            self.observation_space = spaces.Box(
                low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
            )
            self.action_space = spaces.Discrete(3)

        def reset(self, **kwargs: Any) -> np.ndarray:  # type: ignore[override]
            """Reset the wrapped environment and return the observation."""

            _ = kwargs  # Gym forwards unused kwargs
            obs = self.env.reset()
            return obs

        def step(self, action: Any):  # type: ignore[override]
            """Proxy ``AsteroidDodgerEnv.step`` with Gym-style returns."""

            obs, reward, done, info = self.env.step(int(action))
            return obs, reward, done, info

        def render(self, mode: str = "human") -> None:  # type: ignore[override]
            """Rendering is not implemented because the base env is headless."""

            raise NotImplementedError(
                "Rendering via gym wrapper is not implemented in headless mode"
            )

else:

    class GymAsteroidDodgerEnv:  # pragma: no cover - executed without gym
        """Inform users that Gym is required when attempting to instantiate."""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError(
                "gym is not available; install 'gym' to use gym environments"
            )
