import pytest

from src.asteroid_game.config import EnvironmentConfig
from src.asteroid_game.extensions import ExtensionContext
from src.asteroid_game.extensions.prometheus import PrometheusExtension
from src.asteroid_game.observability import EnvEvent, EnvListener, TelemetryCollector


class DummyListener(EnvListener):
    def __init__(self, sink: list[str]) -> None:
        self._sink = sink

    def on_event(self, event: EnvEvent) -> None:
        self._sink.append(event.type.value)


def test_extension_context_lifecycle():
    events: list[str] = []
    collector = TelemetryCollector()
    context = ExtensionContext(
        config=EnvironmentConfig(num_asteroids=1, max_timesteps=1),
        listeners=[collector],
    )

    def summary_hook(_: TelemetryCollector) -> dict[str, int]:
        return {"episodes": len(_.episodes)}

    context.register_listener(DummyListener(events))
    context.register_startup(lambda: events.append("startup"))
    context.register_shutdown(lambda: events.append("shutdown"))
    context.register_summary_hook(summary_hook)
    context.register_health_probe("noop", lambda: {"healthy": True})

    context.run_startup()
    env = context.build_environment()
    env.reset()
    env.step(0)
    context.run_shutdown()

    summary = context.run_summary(collector)
    checks = context.run_health_checks()
    assert summary["episodes"] >= 0
    assert checks["noop"]["healthy"] is True
    assert "startup" in events and "shutdown" in events


def test_prometheus_extension_requires_dependency():
    context = ExtensionContext(config=EnvironmentConfig())
    extension = PrometheusExtension(enable_server=False)
    with pytest.raises(RuntimeError):
        extension.register(context)
