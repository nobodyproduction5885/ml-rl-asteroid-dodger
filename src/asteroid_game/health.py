"""Health and readiness utilities for deployment automation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict

from .env import AsteroidDodgerEnv


@dataclass(slots=True)
class HealthReport:
    """Structured response returned by the health probes."""

    healthy: bool
    details: Dict[str, Any]

    def to_mapping(self) -> Dict[str, Any]:
        return {"healthy": self.healthy, "details": self.details}


@dataclass(slots=True)
class HealthStatus:
    """Aggregate view combining readiness, liveness, and custom checks."""

    healthy: bool
    checks: Dict[str, HealthReport] = field(default_factory=dict)

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "healthy": self.healthy,
            "checks": {
                name: report.to_mapping() for name, report in self.checks.items()
            },
        }


# agent-entrypoint: readiness probes allow automation to validate deployments.
def readiness_probe(**env_kwargs: Any) -> HealthReport:
    """Attempt to construct and reset an environment instance.

    Parameters
    ----------
    **env_kwargs:
        Optional overrides forwarded to :class:`AsteroidDodgerEnv` to test custom
        configurations.
    """

    try:
        env = AsteroidDodgerEnv(**env_kwargs)
        state = env.reset()
    except Exception as exc:  # pragma: no cover - defensive guard
        return HealthReport(healthy=False, details={"error": str(exc)})

    return HealthReport(
        healthy=True,
        details={
            "observation_size": env.observation_size(),
            "num_asteroids": env.num_asteroids,
            "max_timesteps": env.max_timesteps,
            "state_preview": state.tolist(),
        },
    )


def liveness_probe(steps: int = 3, **env_kwargs: Any) -> HealthReport:
    """Perform a short rollout ensuring the simulation advances."""

    try:
        env = AsteroidDodgerEnv(**env_kwargs)
        env.reset()
        for _ in range(max(steps, 1)):
            env.step(0)
    except Exception as exc:  # pragma: no cover - defensive guard
        return HealthReport(healthy=False, details={"error": str(exc)})
    return HealthReport(
        healthy=True,
        details={
            "steps": max(steps, 1),
            "num_asteroids": env.num_asteroids,
            "max_timesteps": env.max_timesteps,
        },
    )


def composite_probe(**probes: Callable[[], HealthReport]) -> HealthStatus:
    """Run multiple probes and aggregate the results."""

    results: Dict[str, HealthReport] = {}
    overall = True
    for name, probe in probes.items():
        report = probe()
        results[name] = report
        overall = overall and report.healthy
    return HealthStatus(healthy=overall, checks=results)


__all__ = [
    "HealthReport",
    "HealthStatus",
    "composite_probe",
    "liveness_probe",
    "readiness_probe",
]
