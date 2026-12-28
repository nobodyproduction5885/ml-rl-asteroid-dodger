"""Command line interface for running headless evaluation loops."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, Literal, Mapping, Protocol, Sequence, cast

from .agents import RandomAgent
from .config import EnvironmentConfig, load_environment_config
from .env import AsteroidDodgerEnv, Observation
from .extensions import ExtensionContext
from .monitoring import (
    MetricsExporterUnavailable,
    OpenTelemetryTracer,
    PrometheusEnvMetrics,
    TraceRecorder,
    start_metrics_server,
)
from .observability import EnvListener, TelemetryCollector
from .plugins import PluginLoadError, load_agent_plugin, load_extension_plugin


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes", type=int, default=1, help="Number of episodes to run."
    )
    parser.add_argument(
        "--config", type=Path, help="Optional path to a JSON/TOML config file."
    )
    parser.add_argument(
        "--max-timesteps",
        type=int,
        default=None,
        help="Maximum timesteps per episode before truncation (default: 500).",
    )
    parser.add_argument(
        "--num-asteroids",
        type=int,
        default=None,
        help="How many asteroids should be simulated (default: 3).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional RNG seed for deterministic runs.",
    )
    parser.add_argument(
        "--agent",
        default="random",
        help="Agent specification (random or module:callable).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-episode summaries (only aggregate stats).",
    )
    env_group = parser.add_argument_group("environment overrides")
    env_group.add_argument(
        "--width", type=int, help="Arena width in pixels (default: 800)."
    )
    env_group.add_argument(
        "--height", type=int, help="Arena height in pixels (default: 600)."
    )
    env_group.add_argument(
        "--player-speed", type=int, help="Player movement speed (default: 5)."
    )
    env_group.add_argument(
        "--asteroid-speed",
        type=int,
        help="Asteroid descent speed in pixels per step (default: 3).",
    )
    env_group.add_argument(
        "--asteroid-radius", type=int, help="Asteroid hit-box radius (default: 20)."
    )
    parser.add_argument(
        "--summary-format",
        choices=("text", "json"),
        default="text",
        help="Output format for run summaries (default: text).",
    )
    parser.add_argument(
        "--summary-file",
        type=Path,
        help=(
            "Optional path to write the run summary. "
            "Printed regardless when not quiet."
        ),
    )
    parser.add_argument(
        "--extension",
        action="append",
        default=[],
        help="Additional runtime extension specified as module:callable.",
    )
    parser.add_argument(
        "--metrics-port",
        type=int,
        help=(
            "Expose Prometheus metrics on the given port "
            "(requires prometheus-client)."
        ),
    )
    parser.add_argument(
        "--metrics-addr",
        default="127.0.0.1",
        help="Bind address for the Prometheus exporter (used with --metrics-port).",
    )
    parser.add_argument(
        "--trace-file",
        type=Path,
        help="Write a JSON trace of environment events to the specified file.",
    )
    parser.add_argument(
        "--otel-service",
        type=str,
        help="Enable OpenTelemetry spans with the provided service name.",
    )
    return parser


class AgentProtocol(Protocol):
    """Protocol representing the minimal agent interface required by the CLI."""

    def select_action(self, state: Observation) -> int: ...


def _resolve_agent(spec: str, env: AsteroidDodgerEnv) -> AgentProtocol:
    if spec == "random":
        return cast(
            AgentProtocol, RandomAgent(action_dim=len(AsteroidDodgerEnv.VALID_ACTIONS))
        )
    try:
        return cast(AgentProtocol, load_agent_plugin(spec, env=env))
    except PluginLoadError as exc:  # pragma: no cover - defensive guard
        raise SystemExit(str(exc))


def run_episode(env: AsteroidDodgerEnv, agent: AgentProtocol) -> None:
    state = env.reset()
    done = False
    while not done:
        action = agent.select_action(state)
        state, _reward, done, _info = env.step(action)


def _build_config(args: argparse.Namespace) -> EnvironmentConfig:
    config = EnvironmentConfig()
    if args.config:
        config = load_environment_config(args.config)
    overrides: Dict[str, Any] = {
        "width": args.width,
        "height": args.height,
        "num_asteroids": args.num_asteroids,
        "max_timesteps": args.max_timesteps,
        "player_speed": args.player_speed,
        "asteroid_speed": args.asteroid_speed,
        "asteroid_radius": args.asteroid_radius,
        "seed": args.seed,
    }
    return config.with_overrides(**overrides)


def _build_extensions(
    config: EnvironmentConfig,
    *,
    args: argparse.Namespace,
    base_listeners: Iterable[EnvListener],
) -> ExtensionContext:
    context = ExtensionContext(config=config, listeners=list(base_listeners))

    if args.metrics_port is not None:
        try:
            metrics = PrometheusEnvMetrics()
        except MetricsExporterUnavailable as exc:  # pragma: no cover - defensive guard
            raise SystemExit(str(exc))
        context.register_listener(metrics)
        context.register_startup(
            lambda: start_metrics_server(args.metrics_port, args.metrics_addr)
        )
        context.register_summary_hook(lambda _: {"prometheus": metrics.snapshot()})
        context.extend_metadata(
            prometheus={"port": args.metrics_port, "addr": args.metrics_addr}
        )

    if args.trace_file is not None:
        trace_recorder = TraceRecorder()
        context.register_listener(trace_recorder)
        context.register_shutdown(lambda: trace_recorder.write(args.trace_file))
        context.register_summary_hook(
            lambda _: {"trace_events": len(trace_recorder.events)}
        )

    if args.otel_service:
        try:
            tracer = OpenTelemetryTracer(service_name=args.otel_service)
        except RuntimeError as exc:  # pragma: no cover - optional dependency warning
            raise SystemExit(str(exc))
        context.register_listener(tracer)
        context.extend_metadata(otel={"service_name": args.otel_service})

    for spec in args.extension:
        extension = load_extension_plugin(spec, config=config)
        extension.register(context)

    context.run_startup()
    return context


def render_summary(
    collector: TelemetryCollector,
    *,
    quiet: bool = False,
    summary_format: Literal["text", "json"] = "text",
    extension_reports: Mapping[str, Any] | None = None,
) -> str:
    aggregate = collector.aggregate()
    if summary_format == "json":
        payload = {
            "episodes": [episode.as_dict() for episode in collector.episodes],
            "aggregate": aggregate,
            "extensions": extension_reports or {},
        }
        return json.dumps(payload, indent=2, sort_keys=True)

    lines = []
    if not quiet:
        for episode in collector.episodes:
            lines.append(
                (
                    "Episode {idx}: reward={reward:.2f} steps={steps} "
                    "collisions={collisions} reason={reason} "
                    "truncated={truncated}"
                ).format(
                    idx=episode.episode_index,
                    reward=episode.total_reward,
                    steps=episode.timesteps,
                    collisions=episode.collisions,
                    reason=episode.termination_reason,
                    truncated=episode.truncated,
                )
            )
    lines.append(
        (
            "Aggregate: episodes={episodes} "
            "avg_reward={average_reward:.2f} "
            "best_reward={best_reward:.2f} "
            "worst_reward={worst_reward:.2f} "
            "collision_rate={collision_rate:.3f} "
            "avg_length={avg_episode_length:.2f}"
        ).format(**aggregate)
    )
    if extension_reports:
        lines.append("Extensions:")
        for key, value in extension_reports.items():
            lines.append(f"  {key}: {value}")
    return "\n".join(lines)


# agent-entrypoint: CLI surface for automated evaluation and regression agents.
def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = _build_config(args)
    config.validate()
    collector = TelemetryCollector()
    context = _build_extensions(config, args=args, base_listeners=[collector])
    env = context.build_environment()

    agent = _resolve_agent(args.agent, env)

    for _ in range(args.episodes):
        run_episode(env, agent)

    extension_reports = context.run_summary(collector)
    output = render_summary(
        collector,
        quiet=args.quiet,
        summary_format=args.summary_format,
        extension_reports=extension_reports,
    )
    if args.summary_file:
        args.summary_file.write_text(output)
    if output:
        print(output)
    context.run_shutdown()
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
