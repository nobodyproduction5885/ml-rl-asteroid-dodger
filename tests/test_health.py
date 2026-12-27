from src.asteroid_game.health import (
    HealthReport,
    HealthStatus,
    composite_probe,
    liveness_probe,
    readiness_probe,
)


def test_liveness_probe_advances_state():
    report = liveness_probe(steps=2, num_asteroids=1, max_timesteps=5)
    assert report.healthy is True
    assert report.details["steps"] == 2


def test_composite_probe_wraps_reports():
    composite = composite_probe(
        readiness=lambda: readiness_probe(num_asteroids=1, max_timesteps=2),
        liveness=lambda: liveness_probe(steps=1, num_asteroids=1, max_timesteps=2),
    )
    assert isinstance(composite, HealthStatus)
    assert composite.healthy is True
    assert set(composite.checks.keys()) == {"readiness", "liveness"}


def test_health_report_to_mapping():
    report = HealthReport(healthy=True, details={"foo": "bar"})
    assert report.to_mapping()["details"]["foo"] == "bar"
