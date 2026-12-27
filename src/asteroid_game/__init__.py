# pragma: simplecov-ignore-file
"""Public package surface for the Asteroid Dodger project.

The package intentionally keeps imports light-weight so that documentation tools
and environments without optional dependencies (``pygame``/``torch``) can still
discover the available helpers.  Each accessor lazily imports the underlying
module to avoid pulling heavy dependencies into processes that only need a
subset of the functionality.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Type

from .config import EnvironmentConfig, load_environment_config
from .extensions import ExtensionContext, ExtensionManager


def run_game(*args: Any, **kwargs: Any) -> None:  # pragma: no cover - requires pygame
    """Launch the interactive pygame demo.

    Parameters
    ----------
    *args, **kwargs:
        Forwarded to :func:`src.asteroid_game.game.main` to control display
        configuration.
    """

    from .game import main

    main(*args, **kwargs)


def get_dqn_agent_class() -> Type["DQNAgent"]:  # pragma: no cover - torch dependency
    """Return the configurable Deep-Q agent implementation."""

    from .dqn_model import DQNAgent

    return DQNAgent


def get_dqn_model_class() -> Type["DQN"]:  # pragma: no cover - torch dependency
    """Return the neural-network architecture used by the classic DQN agent."""

    from .dqn_model import DQN

    return DQN


def train_adversarial_agents(
    *args: Any, **kwargs: Any
) -> Any:  # pragma: no cover - heavy loop
    """Train cooperative and adversarial agents in the multi-ball scenario."""

    from .adver_dqn_asteroid_game import train_agents

    return train_agents(*args, **kwargs)


def get_adversarial_env() -> (
    Type["MultiBallAdversarialAsteroidDodgerEnv"]
):  # pragma: no cover
    """Return the class implementing the adversarial multi-ball environment."""

    from .adver_dqn_asteroid_game import MultiBallAdversarialAsteroidDodgerEnv

    return MultiBallAdversarialAsteroidDodgerEnv


def get_headless_env() -> Type["AsteroidDodgerEnv"]:
    """Expose the numpy-friendly headless environment."""

    from .env import AsteroidDodgerEnv

    return AsteroidDodgerEnv


def readiness_probe(*args: Any, **kwargs: Any):
    """Proxy to :func:`src.asteroid_game.health.readiness_probe`."""

    from .health import readiness_probe as _readiness_probe

    return _readiness_probe(*args, **kwargs)


def liveness_probe(*args: Any, **kwargs: Any):
    """Proxy to :func:`src.asteroid_game.health.liveness_probe`."""

    from .health import liveness_probe as _liveness_probe

    return _liveness_probe(*args, **kwargs)


def composite_probe(*args: Any, **kwargs: Any):
    """Proxy to :func:`src.asteroid_game.health.composite_probe`."""

    from .health import composite_probe as _composite

    return _composite(*args, **kwargs)


if TYPE_CHECKING:  # pragma: no cover - imported only for type checkers
    from .adver_dqn_asteroid_game import MultiBallAdversarialAsteroidDodgerEnv
    from .dqn_model import DQN, DQNAgent
    from .env import AsteroidDodgerEnv


__all__ = [
    "run_game",
    "get_dqn_agent_class",
    "get_dqn_model_class",
    "train_adversarial_agents",
    "get_adversarial_env",
    "get_headless_env",
    "readiness_probe",
    "EnvironmentConfig",
    "ExtensionContext",
    "ExtensionManager",
    "composite_probe",
    "liveness_probe",
    "load_environment_config",
]
