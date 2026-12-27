"""Configuration helpers for the asteroid dodger environment and tooling."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields, replace
from importlib import import_module
from pathlib import Path
from random import Random
from types import ModuleType
from typing import TYPE_CHECKING, Any, Mapping, MutableMapping, Sequence

from .observability import EnvListener

tomllib: ModuleType | None
try:  # pragma: no cover - optional dependency fallback
    tomllib = import_module("tomllib")
except ModuleNotFoundError:  # pragma: no cover - fallback for Python < 3.11
    tomllib = None

if TYPE_CHECKING:  # pragma: no cover - import for type checking only
    from .env import AsteroidDodgerEnv


@dataclass(frozen=True)
class EnvironmentConfig:
    """Declarative configuration used to construct :class:`AsteroidDodgerEnv`."""

    width: int = 800
    height: int = 600
    num_asteroids: int = 3
    max_timesteps: int = 500
    player_speed: int = 5
    asteroid_speed: int = 3
    asteroid_radius: int = 20
    seed: int | None = None

    def validate(self) -> None:
        """Validate fields, raising :class:`ValueError` when invalid."""

        for field_name in (
            "width",
            "height",
            "player_speed",
            "asteroid_speed",
            "asteroid_radius",
        ):
            value = getattr(self, field_name)
            if value <= 0:
                raise ValueError(
                    f"{field_name} must be a positive integer (got {value})."
                )
        if self.num_asteroids <= 0:
            raise ValueError("num_asteroids must be greater than zero.")
        if self.max_timesteps <= 0:
            raise ValueError("max_timesteps must be greater than zero.")

    def build_environment(
        self,
        *,
        listeners: Sequence[EnvListener] | None = None,
        rng: Random | None = None,
    ) -> "AsteroidDodgerEnv":
        """Instantiate :class:`AsteroidDodgerEnv` using the stored parameters."""

        from .env import AsteroidDodgerEnv

        self.validate()
        seed = None if rng is not None else self.seed
        return AsteroidDodgerEnv(
            width=self.width,
            height=self.height,
            num_asteroids=self.num_asteroids,
            max_timesteps=self.max_timesteps,
            player_speed=self.player_speed,
            asteroid_speed=self.asteroid_speed,
            asteroid_radius=self.asteroid_radius,
            rng=rng,
            seed=seed,
            listeners=listeners,
        )

    # agent-safe-task: allows automation to tweak configuration pre-launch.
    def with_overrides(self, **overrides: Any) -> "EnvironmentConfig":
        """Return a new configuration replacing any provided fields."""

        valid_fields = {field.name for field in fields(self)}
        unknown = set(overrides) - valid_fields
        if unknown:
            unknown_str = ", ".join(sorted(unknown))
            raise KeyError(f"Unknown configuration fields: {unknown_str}")
        return replace(self, **{k: v for k, v in overrides.items() if v is not None})

    def to_mapping(self) -> MutableMapping[str, Any]:
        """Serialise the configuration as a JSON-compatible mapping."""

        return {
            "width": self.width,
            "height": self.height,
            "num_asteroids": self.num_asteroids,
            "max_timesteps": self.max_timesteps,
            "player_speed": self.player_speed,
            "asteroid_speed": self.asteroid_speed,
            "asteroid_radius": self.asteroid_radius,
            "seed": self.seed,
        }

    @classmethod
    def from_mapping(cls, mapping: Mapping[str, Any]) -> "EnvironmentConfig":
        """Build a configuration from a mapping such as decoded JSON/TOML."""

        known_fields = {field.name for field in fields(cls)}
        unexpected = set(mapping) - known_fields
        if unexpected:
            unexpected_str = ", ".join(sorted(unexpected))
            raise KeyError(f"Unexpected configuration keys: {unexpected_str}")
        return cls(**{key: mapping[key] for key in mapping})

    @classmethod
    def load(cls, path: str | Path) -> "EnvironmentConfig":
        """Load configuration data from ``path`` (JSON or TOML)."""

        file_path = Path(path)
        if not file_path.exists():
            raise FileNotFoundError(file_path)
        suffix = file_path.suffix.lower()
        if suffix in {".json"}:
            payload = json.loads(file_path.read_text())
        elif suffix in {".toml", ".tml"}:
            if tomllib is None:
                raise RuntimeError(
                    "TOML configuration requested but tomllib is unavailable"
                )
            payload = tomllib.loads(file_path.read_text())
        else:
            raise ValueError(f"Unsupported configuration format for '{file_path}'.")
        if not isinstance(payload, Mapping):
            raise TypeError("Configuration root must be a mapping of keys to values.")
        return cls.from_mapping(payload)


def load_environment_config(path: str | Path) -> EnvironmentConfig:
    """Convenience wrapper returning :class:`EnvironmentConfig.load`."""

    return EnvironmentConfig.load(path)


__all__ = ["EnvironmentConfig", "load_environment_config"]
