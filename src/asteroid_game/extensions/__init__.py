"""Extension scaffolding used to compose runtime plugins and automation hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Mapping,
    MutableMapping,
    Protocol,
    Sequence,
)

from ..observability import EnvListener, TelemetryCollector

if TYPE_CHECKING:  # pragma: no cover - imports for type checking only
    from ..config import EnvironmentConfig
    from ..env import AsteroidDodgerEnv


class Extension(Protocol):
    """Runtime extension capable of mutating the execution context."""

    def register(self, context: "ExtensionContext") -> None:
        """Apply configuration to the provided :class:`ExtensionContext`."""


StartupHook = Callable[[], None]
ShutdownHook = Callable[[], None]
SummaryHook = Callable[[TelemetryCollector], Mapping[str, Any]]
HealthProbe = Callable[[], Mapping[str, Any]]


@dataclass(slots=True)
class ExtensionContext:
    """Mutable view shared with extensions prior to environment construction."""

    config: "EnvironmentConfig"
    listeners: List[EnvListener] = field(default_factory=list)
    metadata: MutableMapping[str, Any] = field(default_factory=dict)
    startup_hooks: List[StartupHook] = field(default_factory=list)
    shutdown_hooks: List[ShutdownHook] = field(default_factory=list)
    summary_hooks: List[SummaryHook] = field(default_factory=list)
    health_probes: Dict[str, HealthProbe] = field(default_factory=dict)

    def register_listener(self, listener: EnvListener) -> None:
        self.listeners.append(listener)

    def register_startup(self, hook: StartupHook) -> None:
        self.startup_hooks.append(hook)

    def register_shutdown(self, hook: ShutdownHook) -> None:
        self.shutdown_hooks.append(hook)

    def register_summary_hook(self, hook: SummaryHook) -> None:
        self.summary_hooks.append(hook)

    def extend_metadata(self, **values: Any) -> None:
        self.metadata.update(values)

    def register_health_probe(self, name: str, probe: HealthProbe) -> None:
        self.health_probes[name] = probe

    def build_environment(self) -> "AsteroidDodgerEnv":
        from ..config import EnvironmentConfig

        config = self.config
        if not isinstance(
            config, EnvironmentConfig
        ):  # pragma: no cover - defensive guard
            raise TypeError(
                "ExtensionContext.config must be an EnvironmentConfig instance"
            )
        return config.build_environment(listeners=list(self.listeners))

    def run_startup(self) -> None:
        for hook in self.startup_hooks:
            hook()

    def run_shutdown(self) -> None:
        for hook in reversed(self.shutdown_hooks):
            hook()

    def run_summary(self, collector: TelemetryCollector) -> MutableMapping[str, Any]:
        payload: MutableMapping[str, Any] = {}
        for hook in self.summary_hooks:
            payload.update(hook(collector))
        return payload

    def run_health_checks(self) -> Mapping[str, Mapping[str, Any]]:
        return {name: probe() for name, probe in self.health_probes.items()}


@dataclass(slots=True)
class ExtensionManager:
    """Coordinator responsible for invoking a sequence of extensions."""

    extensions: Sequence[Extension] = field(default_factory=tuple)

    def configure(
        self,
        *,
        config: "EnvironmentConfig",
        base_listeners: Iterable[EnvListener] = (),
    ) -> ExtensionContext:
        context = ExtensionContext(config=config, listeners=list(base_listeners))
        for extension in self.extensions:
            extension.register(context)
        return context


from .prometheus import PrometheusExtension, build_extension

__all__ = [
    "Extension",
    "ExtensionContext",
    "ExtensionManager",
    "PrometheusExtension",
    "build_extension",
]
