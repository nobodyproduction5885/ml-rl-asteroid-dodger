"""Reference extension wiring Prometheus metrics into the runtime."""

from __future__ import annotations

from dataclasses import dataclass

from ..monitoring import (
    MetricsExporterUnavailable,
    PrometheusEnvMetrics,
    start_metrics_server,
)
from . import Extension, ExtensionContext


@dataclass(slots=True)
class PrometheusExtension(Extension):
    """Attach a Prometheus collector and optionally expose an HTTP endpoint."""

    port: int = 9102
    addr: str = "127.0.0.1"
    namespace: str = "asteroid_dodger"
    enable_server: bool = True

    def register(self, context: ExtensionContext) -> None:
        try:
            metrics = PrometheusEnvMetrics(namespace=self.namespace)
        except MetricsExporterUnavailable as exc:
            raise RuntimeError(str(exc)) from exc

        context.register_listener(metrics)
        context.register_summary_hook(lambda _: {"prometheus": metrics.snapshot()})
        context.extend_metadata(
            prometheus={
                "namespace": self.namespace,
                "port": self.port,
                "addr": self.addr,
            }
        )

        if self.enable_server:
            context.register_startup(lambda: start_metrics_server(self.port, self.addr))


def build_extension(
    *, port: int = 9102, addr: str = "127.0.0.1", namespace: str = "asteroid_dodger"
) -> Extension:
    """Factory used by plugin loaders to instantiate the extension."""

    return PrometheusExtension(port=port, addr=addr, namespace=namespace)


__all__ = ["PrometheusExtension", "build_extension"]
