"""Monitoring adapters bridging environment events with metrics and traces."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, MutableMapping, Optional

from .observability import EnvEvent, EnvEventType, EnvListener

try:  # pragma: no cover - optional dependency wiring
    from prometheus_client import Counter, Gauge, Histogram, start_http_server
except ModuleNotFoundError:  # pragma: no cover - degrade gracefully when unavailable
    Counter = Gauge = Histogram = start_http_server = None  # type: ignore[assignment]


class MetricsExporterUnavailable(RuntimeError):
    """Raised when optional metric backends cannot be imported."""


@dataclass(slots=True)
class PrometheusEnvMetrics(EnvListener):
    """Translate :class:`EnvEvent` notifications into Prometheus metrics."""

    namespace: str = "asteroid_dodger"
    subsystem: str = "env"
    _episodes: int = 0
    _steps: int = 0
    _collisions: int = 0

    def __post_init__(self) -> None:
        if Counter is None or Gauge is None or Histogram is None:
            raise MetricsExporterUnavailable(
                "prometheus_client is required for Prometheus metrics support."
            )
        self._episode_counter = Counter(
            "episodes_total",
            "Number of completed episodes.",
            namespace=self.namespace,
            subsystem=self.subsystem,
        )
        self._collision_counter = Counter(
            "collisions_total",
            "Number of collisions across all episodes.",
            namespace=self.namespace,
            subsystem=self.subsystem,
        )
        self._timestep_histogram = Histogram(
            "episode_length",
            "Distribution of episode lengths (timesteps).",
            namespace=self.namespace,
            subsystem=self.subsystem,
            buckets=(1, 5, 10, 25, 50, 100, 250, 500, 1000),
        )
        self._reward_histogram = Histogram(
            "episode_reward",
            "Distribution of episode return values.",
            namespace=self.namespace,
            subsystem=self.subsystem,
            buckets=(-100.0, -50.0, -10.0, 0.0, 10.0, 25.0, 50.0, 100.0, 250.0),
        )
        self._active_timesteps = Gauge(
            "active_timesteps",
            "Current timestep within the active episode.",
            namespace=self.namespace,
            subsystem=self.subsystem,
        )

    # ------------------------------------------------------------------
    # EnvListener API
    # ------------------------------------------------------------------
    def on_event(self, event: EnvEvent) -> None:
        if event.type is EnvEventType.RESET:
            self._active_timesteps.set(0)
        elif event.type is EnvEventType.STEP:
            self._steps += 1
            self._active_timesteps.set(event.timestep)
        elif event.type is EnvEventType.COLLISION:
            self._collisions += 1
            self._collision_counter.inc()
        elif event.type is EnvEventType.EPISODE_END:
            reward = float(event.payload.get("reward", 0.0))
            truncated = bool(event.payload.get("truncated", False))
            length = event.timestep
            self._episodes += 1
            self._episode_counter.inc()
            self._timestep_histogram.observe(length)
            self._reward_histogram.observe(reward)
            if truncated:
                self._active_timesteps.set(0)

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def snapshot(self) -> MutableMapping[str, Any]:
        """Return lightweight counters for summary rendering."""

        return {
            "episodes": self._episodes,
            "collisions": self._collisions,
            "steps": self._steps,
        }


def start_metrics_server(port: int, addr: str = "127.0.0.1") -> None:
    """Start the Prometheus exposition server if available."""

    if start_http_server is None:
        raise MetricsExporterUnavailable(
            "prometheus_client is required to expose a metrics HTTP endpoint."
        )
    start_http_server(port, addr=addr)


@dataclass(slots=True)
class TraceRecorder(EnvListener):
    """Collect a JSON trace describing environment events over time."""

    monotonic: bool = True
    _events: List[Dict[str, Any]] = field(default_factory=list)
    _start: float = field(default_factory=time.perf_counter)

    def on_event(self, event: EnvEvent) -> None:  # noqa: D401 - short hook
        """Record the event with a monotonic timestamp."""

        timestamp = time.perf_counter() if self.monotonic else time.time()
        self._events.append(
            {
                "timestamp": timestamp - self._start,
                "timestep": event.timestep,
                "type": event.type.value,
                "payload": dict(event.payload),
            }
        )

    @property
    def events(self) -> List[Dict[str, Any]]:
        """Return a copy of recorded events for downstream processing."""

        return list(self._events)

    def reset(self) -> None:
        """Clear recorded events and restart the timer."""

        self._events.clear()
        self._start = time.perf_counter()

    def write(self, path: Path) -> None:
        """Serialise the collected trace to ``path`` in JSON format."""

        payload = {"events": self._events}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True))


class OpenTelemetryTracer(EnvListener):
    """Emit OpenTelemetry spans for each episode and events as span logs."""

    def __init__(self, service_name: str = "asteroid-dodger") -> None:
        try:
            from opentelemetry import trace  # type: ignore
        except ModuleNotFoundError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "opentelemetry-sdk is required for OpenTelemetry tracing support."
            ) from exc

        self._trace = trace
        self._tracer = trace.get_tracer(service_name)
        self._current_episode: Optional[int] = None
        self._episode_counter = 0
        self._spans: Dict[int, Any] = {}

    def on_event(self, event: EnvEvent) -> None:
        if event.type is EnvEventType.RESET:
            self._start_episode(event)
        elif event.type is EnvEventType.COLLISION:
            self._record_event("collision", event)
        elif event.type is EnvEventType.STEP:
            self._record_event("step", event)
        elif event.type is EnvEventType.EPISODE_END:
            self._end_episode(event)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _active_span(self) -> Any | None:
        if self._current_episode is None:
            return None
        return self._spans.get(self._current_episode)

    def _start_episode(self, event: EnvEvent) -> None:
        episode_index = self._episode_counter
        self._episode_counter += 1
        self._current_episode = episode_index
        span = self._tracer.start_span(
            name="episode",
            attributes={
                "episode.index": episode_index,
                "episode.seed": event.payload.get("seed"),
            },
        )
        self._spans[episode_index] = span

    def _record_event(self, name: str, event: EnvEvent) -> None:
        span = self._active_span()
        if span is None:
            return
        attributes = {f"payload.{key}": value for key, value in event.payload.items()}
        span.add_event(name, attributes=attributes)

    def _end_episode(self, event: EnvEvent) -> None:
        span = self._active_span()
        if span is None:
            return
        span.set_attribute("episode.reward", float(event.payload.get("reward", 0.0)))
        span.set_attribute(
            "episode.truncated", bool(event.payload.get("truncated", False))
        )
        span.set_attribute(
            "episode.reason", str(event.payload.get("reason", "unknown"))
        )
        span.end()
        if self._current_episode is not None:
            self._spans.pop(self._current_episode, None)
        self._current_episode = None


__all__ = [
    "MetricsExporterUnavailable",
    "OpenTelemetryTracer",
    "PrometheusEnvMetrics",
    "TraceRecorder",
    "start_metrics_server",
]
