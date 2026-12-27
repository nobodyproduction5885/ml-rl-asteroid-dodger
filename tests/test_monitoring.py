import sys
import types

import pytest

from src.asteroid_game.monitoring import (
    MetricsExporterUnavailable,
    OpenTelemetryTracer,
    PrometheusEnvMetrics,
    start_metrics_server,
)
from src.asteroid_game.observability import EnvEvent, EnvEventType


def test_prometheus_metrics_requires_dependency(monkeypatch):
    monkeypatch.setattr("src.asteroid_game.monitoring.Counter", None)
    monkeypatch.setattr("src.asteroid_game.monitoring.Gauge", None)
    monkeypatch.setattr("src.asteroid_game.monitoring.Histogram", None)
    with pytest.raises(MetricsExporterUnavailable):
        PrometheusEnvMetrics()


def test_prometheus_metrics_snapshot(monkeypatch):
    class DummyMetric:
        def __init__(self, *args, **kwargs):
            self.value = 0

        def inc(self, value: int = 1) -> None:
            self.value += value

        def observe(self, value: float) -> None:
            self.value = value

        def set(self, value: float) -> None:
            self.value = value

    monkeypatch.setattr("src.asteroid_game.monitoring.Counter", DummyMetric)
    monkeypatch.setattr("src.asteroid_game.monitoring.Gauge", DummyMetric)
    monkeypatch.setattr("src.asteroid_game.monitoring.Histogram", DummyMetric)
    metrics = PrometheusEnvMetrics()
    metrics.on_event(EnvEvent(type=EnvEventType.RESET, timestep=0, payload={}))
    metrics.on_event(
        EnvEvent(type=EnvEventType.STEP, timestep=1, payload={"reward": 1.0})
    )
    metrics.on_event(EnvEvent(type=EnvEventType.COLLISION, timestep=1, payload={}))
    metrics.on_event(
        EnvEvent(
            type=EnvEventType.EPISODE_END,
            timestep=1,
            payload={"reward": 1.0, "truncated": False},
        )
    )
    snapshot = metrics.snapshot()
    assert snapshot["episodes"] == 1
    assert snapshot["collisions"] == 1
    assert snapshot["steps"] == 1


def test_start_metrics_server_requires_dependency(monkeypatch):
    monkeypatch.setattr("src.asteroid_game.monitoring.start_http_server", None)
    with pytest.raises(MetricsExporterUnavailable):
        start_metrics_server(9102)


def test_open_telemetry_tracer_records_events(monkeypatch):
    class FakeSpan:
        def __init__(
            self, name: str, attributes: dict[str, object] | None = None
        ) -> None:
            self.name = name
            self.attributes = attributes or {}
            self.events = []
            self.ended = False

        def add_event(
            self, name: str, attributes: dict[str, object] | None = None
        ) -> None:
            self.events.append((name, attributes or {}))

        def set_attribute(self, key: str, value: object) -> None:
            self.attributes[key] = value

        def end(self) -> None:
            self.ended = True

    class FakeTracer:
        def __init__(self) -> None:
            self.spans = []

        def start_span(
            self, name: str, attributes: dict[str, object] | None = None
        ) -> FakeSpan:
            span = FakeSpan(name, attributes)
            self.spans.append(span)
            return span

    class FakeTrace:
        def __init__(self) -> None:
            self.tracer = FakeTracer()

        def get_tracer(self, service_name: str) -> FakeTracer:
            return self.tracer

    fake_trace = FakeTrace()
    monkeypatch.setitem(
        sys.modules, "opentelemetry", types.SimpleNamespace(trace=fake_trace)
    )
    tracer = OpenTelemetryTracer(service_name="test-service")
    tracer.on_event(EnvEvent(type=EnvEventType.RESET, timestep=0, payload={}))
    tracer.on_event(
        EnvEvent(type=EnvEventType.STEP, timestep=1, payload={"reward": 1.0})
    )
    tracer.on_event(
        EnvEvent(
            type=EnvEventType.EPISODE_END,
            timestep=1,
            payload={"reward": 1.0, "reason": "timeout", "truncated": False},
        )
    )
    span = fake_trace.tracer.spans[0]
    assert span.ended is True
    assert span.attributes["episode.reason"] == "timeout"
    assert any(event[0] == "step" for event in span.events)
