"""Headless numpy-based environment mirroring the Asteroid Dodger mechanics.

This module intentionally stays free of heavyweight dependencies so it can be
imported in documentation builds and lightweight testing environments. The
environment mirrors the original pygame game logic but trims any rendering so
that agents can interact with it through a NumPy state vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import TYPE_CHECKING, Any, Dict, Final, List, Sequence, Tuple, TypeAlias

from .observability import EnvEvent, EnvEventType, EnvListener

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    import numpy as np
    import numpy.typing as npt

    from .config import EnvironmentConfig

    FloatArray: TypeAlias = npt.NDArray[np.float32]
    Observation: TypeAlias = FloatArray
else:  # pragma: no cover - runtime fallback uses duck typing
    try:  # prefer real numpy
        import numpy as np
    except ModuleNotFoundError:  # fallback for minimal environments
        from . import mini_numpy as np

    FloatArray = Any  # type: ignore[assignment]
    Observation = Any  # type: ignore[assignment]

InfoDict: TypeAlias = Dict[str, float | int | str | bool]


@dataclass(slots=True)
class Asteroid:
    """Mutable data container describing a single asteroid."""

    x: int
    y: int

    @classmethod
    def random(cls, rng: Random, width: int, height: int, radius: int) -> "Asteroid":
        """Create an asteroid positioned just above the visible play area."""

        x = rng.randint(radius, width - radius)
        y = rng.randint(-height, -radius)
        return cls(x=x, y=y)

    def descend(self, speed: int) -> None:
        """Move the asteroid downwards by ``speed`` pixels."""

        self.y += speed

    def needs_respawn(self, height: int, radius: int) -> bool:
        """Return ``True`` when the asteroid has travelled beyond the arena."""

        return self.y - radius > height

    def respawn(self, rng: Random, width: int, height: int, radius: int) -> None:
        """Reposition the asteroid to a new random entry point."""

        self.x = rng.randint(radius, width - radius)
        self.y = rng.randint(-height, -radius)

    def normalised_coordinates(self, width: int, height: int) -> Tuple[float, float]:
        """Return the asteroid location as values in the range ``[0, 1]``."""

        return (self.x / width, self.y / height)


class AsteroidDodgerEnv:
    """Simple environment for asteroid dodging suitable for testing and RL loops.

    The environment exposes a compact state vector where each coordinate is
    normalised to ``[0, 1]`` so agents can operate directly on the returned
    numpy arrays without additional scaling.

    State layout
        ``[player_x_norm, asteroid1_x_norm, asteroid1_y_norm, ...]``

    Actions
        ``0`` (no-op), ``1`` (move left), ``2`` (move right)
    """

    VALID_ACTIONS: Final[Tuple[int, ...]] = (0, 1, 2)
    STATE_SIZE_PER_ASTEROID: Final[int] = 2

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        num_asteroids: int = 3,
        max_timesteps: int = 500,
        *,
        rng: Random | None = None,
        seed: int | None = None,
        player_speed: int = 5,
        asteroid_speed: int = 3,
        asteroid_radius: int = 20,
        listeners: Sequence[EnvListener] | None = None,
    ) -> None:
        """Initialise an environment with the provided geometry and RNG options."""

        if rng is not None and seed is not None:
            raise ValueError("Provide either `rng` or `seed`, not both.")
        if width <= 0 or height <= 0:
            raise ValueError("Environment dimensions must be positive integers.")
        if num_asteroids <= 0:
            raise ValueError("The environment requires at least one asteroid.")
        if max_timesteps <= 0:
            raise ValueError("`max_timesteps` must be a positive integer.")
        if player_speed <= 0:
            raise ValueError("`player_speed` must be a positive integer.")
        if asteroid_speed <= 0:
            raise ValueError("`asteroid_speed` must be a positive integer.")
        if asteroid_radius <= 0:
            raise ValueError("`asteroid_radius` must be a positive integer.")

        self.width = width
        self.height = height
        self.player_width = 50
        self.player_height = 40
        self.player_speed = player_speed
        self.asteroid_radius = asteroid_radius
        self.asteroid_speed = asteroid_speed
        self.num_asteroids = num_asteroids
        self.max_timesteps = max_timesteps
        self._rng = rng or Random(seed)
        self.player_x: int = 0
        self.player_y: int = 0
        self.asteroids: List[Asteroid] = []
        self.timestep: int = 0
        self._state_buffer: FloatArray = np.zeros(
            1 + self.STATE_SIZE_PER_ASTEROID * self.num_asteroids, dtype=np.float32
        )
        self._listeners: List[EnvListener] = list(listeners or [])
        self.reset()
        # agent-safe-task: expose difficulty knobs (e.g., variable asteroid sizes).

    def reset(self) -> Observation:
        """Reset the environment and return the initial observation."""

        self.player_x = self.width // 2 - self.player_width // 2
        self.player_y = self.height - self.player_height - 10
        self.asteroids = [self._create_asteroid() for _ in range(self.num_asteroids)]
        self.timestep = 0
        self._update_state_buffer()
        state = self.get_state()
        self._emit_event(EnvEventType.RESET, state=state.copy())
        return state

    def get_state(self) -> Observation:
        """Return the current normalised observation as a numpy array."""

        return self._state_buffer.copy()

    def step(self, action: int) -> Tuple[Observation, float, bool, InfoDict]:
        """Apply an action and advance the simulation by one tick."""

        self._validate_action(action)
        self._apply_player_action(action)

        collision = False
        for asteroid in self.asteroids:
            asteroid.descend(self.asteroid_speed)
            if asteroid.needs_respawn(self.height, self.asteroid_radius):
                asteroid.respawn(
                    self._rng, self.width, self.height, self.asteroid_radius
                )
            if self._collides_with_player(asteroid):
                collision = True
                self._emit_event(
                    EnvEventType.COLLISION,
                    asteroid_x=asteroid.x,
                    asteroid_y=asteroid.y,
                    player_x=self.player_x,
                    player_y=self.player_y,
                )

        reward = 1.0 if not collision else -100.0
        self.timestep += 1
        done = collision or (self.timestep >= self.max_timesteps)
        self._update_state_buffer()
        state = self.get_state()
        info: InfoDict = {
            "timestep": self.timestep,
            "max_timesteps": self.max_timesteps,
            "collision": collision,
        }

        reason = "collision" if collision else "timeout"
        truncated = bool(not collision and self.timestep >= self.max_timesteps)
        self._emit_event(
            EnvEventType.STEP,
            reward=reward,
            done=done,
            state=state.copy(),
            action=action,
            info=info.copy(),
        )
        if done:
            info.update(
                {
                    "termination_reason": reason,
                    "truncated": truncated,
                }
            )
            self._emit_event(
                EnvEventType.EPISODE_END,
                reward=reward,
                reason=reason,
                truncated=truncated,
            )
        return state, reward, done, info

    # ------------------------------------------------------------------
    # Internal helpers (kept small for clarity and dedicated testing)
    # ------------------------------------------------------------------
    def _create_asteroid(self) -> Asteroid:
        """Spawn a new asteroid just above the play area."""

        return Asteroid.random(self._rng, self.width, self.height, self.asteroid_radius)

    def _validate_action(self, action: int) -> None:
        """Ensure the provided action is one of the supported options."""

        if action not in self.VALID_ACTIONS:
            raise ValueError(
                f"Invalid action {action}; expected one of {self.VALID_ACTIONS}."
            )

    def _apply_player_action(self, action: int) -> None:
        """Update the player position respecting arena boundaries."""

        if action == 1:
            self.player_x -= self.player_speed
        elif action == 2:
            self.player_x += self.player_speed
        self.player_x = int(np.clip(self.player_x, 0, self.width - self.player_width))

    def _collides_with_player(self, asteroid: Asteroid) -> bool:
        """Return ``True`` when the asteroid overlaps with the player sprite."""

        within_horizontal = (
            self.player_x < asteroid.x < self.player_x + self.player_width
        )
        within_vertical = (
            self.player_y
            < asteroid.y + self.asteroid_radius
            < self.player_y + self.player_height
        )
        return within_horizontal and within_vertical

    # The following methods are exposed for the benefit of deterministic testing.
    # They are intentionally lightweight wrappers over python built-ins.
    def _rng_integers(self, low: int, high: int) -> int:
        """Return a pseudo-random integer from the environment RNG."""

        return self._rng.randint(low, high)

    def sample_actions(self, batch_size: int) -> List[int]:
        """Sample a batch of valid actions from the environment RNG."""

        return [int(self._rng.choice(self.VALID_ACTIONS)) for _ in range(batch_size)]

    def observation_size(self) -> int:
        """Return the length of the flattened observation vector."""

        return int(self._state_buffer.size)

    # ------------------------------------------------------------------
    # Observer management
    # ------------------------------------------------------------------
    def register_listener(self, listener: EnvListener) -> None:
        """Register an :class:`EnvListener` for future events."""

        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_listener(self, listener: EnvListener) -> None:
        """Remove a previously registered listener if present."""

        if listener in self._listeners:
            self._listeners.remove(listener)

    def listeners(self) -> Tuple[EnvListener, ...]:
        """Return an immutable snapshot of the registered listeners."""

        return tuple(self._listeners)

    @classmethod
    def from_config(
        cls,
        config: "EnvironmentConfig",
        *,
        listeners: Sequence[EnvListener] | None = None,
        rng: Random | None = None,
    ) -> "AsteroidDodgerEnv":
        """Instantiate the environment using an :class:`EnvironmentConfig`."""

        from .config import EnvironmentConfig  # local import to avoid cycles

        if not isinstance(config, EnvironmentConfig):
            raise TypeError("config must be an EnvironmentConfig instance")
        seed = None if rng is not None else config.seed
        return cls(
            width=config.width,
            height=config.height,
            num_asteroids=config.num_asteroids,
            max_timesteps=config.max_timesteps,
            player_speed=config.player_speed,
            asteroid_speed=config.asteroid_speed,
            asteroid_radius=config.asteroid_radius,
            rng=rng,
            seed=seed,
            listeners=listeners,
        )

    def _update_state_buffer(self) -> None:
        """Populate the cached observation buffer with the latest state."""

        self._state_buffer[0] = self.player_x / self.width
        offset = 1
        for asteroid in self.asteroids:
            x_norm, y_norm = asteroid.normalised_coordinates(self.width, self.height)
            x_norm = float(np.clip(x_norm, 0.0, 1.0))
            y_norm = float(np.clip(y_norm, 0.0, 1.0))
            self._state_buffer[offset] = x_norm
            self._state_buffer[offset + 1] = y_norm
            offset += self.STATE_SIZE_PER_ASTEROID
        if offset < self._state_buffer.size:
            self._state_buffer[offset:] = 0.0

    # agent-entrypoint: Observability bridge used by metrics and automation hooks.
    def _emit_event(self, event_type: EnvEventType, **payload: Any) -> None:
        """Notify listeners of an environment event."""

        if not self._listeners:
            return
        event = EnvEvent(type=event_type, timestep=self.timestep, payload=payload)
        for listener in list(self._listeners):
            listener.on_event(event)


__all__ = ["Asteroid", "AsteroidDodgerEnv", "InfoDict", "Observation"]
