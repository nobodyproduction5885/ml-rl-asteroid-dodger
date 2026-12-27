# pragma: simplecov-ignore-file
"""Observability primitives for the headless asteroid dodger environment.

The project intentionally avoids hard dependencies on metric backends so these
helpers focus on providing structured events that can be consumed by logging,
metric, or tracing adapters.  Environments emit :class:`EnvEvent` instances to
registered listeners whenever notable state changes occur.  Collectors can then
translate these events into counters, dashboards, or unit-test assertions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Dict,
    List,
    Mapping,
    MutableMapping,
    Optional,
    Protocol,
)


class EnvEventType(str, Enum):
    """Enumeration describing the different lifecycle hooks for the environment."""

    RESET = "reset"
    STEP = "step"
    COLLISION = "collision"
    EPISODE_END = "episode_end"


@dataclass(frozen=True)
class EnvEvent:
    """Structured description of an event emitted by the environment."""

    type: EnvEventType
    timestep: int
    payload: Mapping[str, Any] = field(default_factory=dict)

    def get(self, key: str, default: Any | None = None) -> Any:
        """Convenience accessor mirroring :class:`dict` for ergonomic use."""

        return self.payload.get(key, default)


class EnvListener(Protocol):
    """Protocol implemented by observers interested in environment events."""

    def on_event(self, event: EnvEvent) -> None:
        """Handle an :class:`EnvEvent` emitted by the environment."""


@dataclass(slots=True)
class EpisodeMetrics:
    """Structured summary produced after an episode completes."""

    episode_index: int
    timesteps: int = 0
    total_reward: float = 0.0
    collisions: int = 0
    resets: int = 0
    termination_reason: str = "unknown"
    truncated: bool = False

    def as_dict(self) -> Dict[str, Any]:
        """Return a dictionary representation suitable for serialisation."""

        return {
            "episode_index": self.episode_index,
            "timesteps": self.timesteps,
            "total_reward": self.total_reward,
            "collisions": self.collisions,
            "resets": self.resets,
            "termination_reason": self.termination_reason,
            "truncated": self.truncated,
        }


class TelemetryCollector(EnvListener):
    """Collect episode level metrics from a stream of environment events."""

    def __init__(self) -> None:
        self._episodes: List[EpisodeMetrics] = []
        self._current: Optional[EpisodeMetrics] = None

    # ------------------------------------------------------------------
    # EnvListener API
    # ------------------------------------------------------------------
    def on_event(self, event: EnvEvent) -> None:  # noqa: D401 - short handler
        """Process the provided event to build telemetry summaries."""

        if event.type is EnvEventType.RESET:
            self._handle_reset(event)
        elif event.type is EnvEventType.STEP:
            self._handle_step(event)
        elif event.type is EnvEventType.COLLISION:
            self._handle_collision()
        elif event.type is EnvEventType.EPISODE_END:
            self._handle_episode_end(event)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    @property
    def episodes(self) -> List[EpisodeMetrics]:
        """Return recorded episode metrics (immutable view)."""

        return list(self._episodes)

    # agent-safe-task: analytics agents can extend this aggregation routine.
    def aggregate(self) -> MutableMapping[str, Any]:
        """Aggregate simple statistics across all recorded episodes."""

        episodes = self._episodes
        if not episodes:
            return {
                "episodes": 0,
                "timesteps": 0,
                "total_reward": 0.0,
                "average_reward": 0.0,
                "collision_rate": 0.0,
                "best_reward": 0.0,
                "worst_reward": 0.0,
                "avg_episode_length": 0.0,
                "max_episode_length": 0,
                "truncated_episodes": 0,
            }

        timesteps = sum(ep.timesteps for ep in episodes)
        total_reward = sum(ep.total_reward for ep in episodes)
        collisions = sum(ep.collisions for ep in episodes)
        best_reward = max(ep.total_reward for ep in episodes)
        worst_reward = min(ep.total_reward for ep in episodes)
        max_length = max(ep.timesteps for ep in episodes)
        truncated = sum(1 for ep in episodes if ep.truncated)
        return {
            "episodes": len(episodes),
            "timesteps": timesteps,
            "total_reward": total_reward,
            "average_reward": total_reward / len(episodes),
            "collision_rate": collisions / max(timesteps, 1),
            "best_reward": best_reward,
            "worst_reward": worst_reward,
            "avg_episode_length": timesteps / len(episodes),
            "max_episode_length": max_length,
            "truncated_episodes": truncated,
        }

    def reset(self) -> None:
        """Clear any accumulated telemetry and forget the current episode."""

        self._episodes.clear()
        self._current = None

    # ------------------------------------------------------------------
    # Internal handlers
    # ------------------------------------------------------------------
    def _ensure_current(self) -> EpisodeMetrics:
        if self._current is None:
            self._current = EpisodeMetrics(episode_index=len(self._episodes))
        return self._current

    def _handle_reset(self, event: EnvEvent) -> None:
        # When a reset occurs before the previous episode emitted a terminal
        # event we treat it as an implicit truncation.
        if self._current is not None and self._current not in self._episodes:
            self._current.termination_reason = "reset"
            self._current.truncated = True
            self._episodes.append(self._current)
        self._current = EpisodeMetrics(episode_index=len(self._episodes), resets=1)

    def _handle_step(self, event: EnvEvent) -> None:
        current = self._ensure_current()
        current.timesteps += 1
        current.total_reward += float(event.get("reward", 0.0))

    def _handle_collision(self) -> None:
        current = self._ensure_current()
        current.collisions += 1

    def _handle_episode_end(self, event: EnvEvent) -> None:
        current = self._ensure_current()
        if current in self._episodes:
            return
        payload = event.payload
        current.termination_reason = str(payload.get("reason", "unknown"))
        current.truncated = bool(payload.get("truncated", False))
        self._episodes.append(current)
        self._current = None


class StructuredLogger(EnvListener):  # pragma: no cover - thin logging wrapper
    """Lightweight adapter that forwards events to the :mod:`logging` module."""

    def __init__(self, logger: Any) -> None:  # pragma: no cover - trivial wrapper
        self._logger = logger

    def on_event(
        self, event: EnvEvent
    ) -> None:  # pragma: no cover - logging side effects
        self._logger.info(
            "env_event",
            extra={
                "event_type": event.type.value,
                "timestep": event.timestep,
                "payload": dict(event.payload),
            },
        )


__all__ = [
    "EnvEvent",
    "EnvEventType",
    "EnvListener",
    "EpisodeMetrics",
    "TelemetryCollector",
    "StructuredLogger",
]
