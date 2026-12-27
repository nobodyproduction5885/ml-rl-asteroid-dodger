"""Tests for the command line utilities."""

from __future__ import annotations

import json

import pytest

from src.asteroid_game import readiness_probe
from src.asteroid_game.cli import _resolve_agent, main, render_summary, run_episode
from src.asteroid_game.env import AsteroidDodgerEnv
from src.asteroid_game.monitoring import TraceRecorder
from src.asteroid_game.observability import EnvEvent, EnvEventType, TelemetryCollector


def test_cli_render_summary_and_episode_execution():
    env = AsteroidDodgerEnv(num_asteroids=1, max_timesteps=1, seed=21)
    collector = TelemetryCollector()
    env.register_listener(collector)
    agent = _resolve_agent("random", env)

    run_episode(env, agent)
    summary = render_summary(collector)
    assert "Aggregate" in summary


def test_readiness_probe_exports_via_package():
    report = readiness_probe(num_asteroids=1, max_timesteps=2)
    assert report.healthy is True


def test_cli_main_quiet_mode(capsys):
    exit_code = main(["--episodes", "1", "--max-timesteps", "1", "--quiet"])
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "Aggregate" in captured.out


def test_resolve_agent_errors():
    env = AsteroidDodgerEnv(num_asteroids=1, max_timesteps=1, seed=5)
    with pytest.raises(SystemExit):
        _resolve_agent("missing.module:factory", env)


def test_cli_supports_json_summary_and_file(tmp_path, capsys):
    output_path = tmp_path / "summary.json"
    exit_code = main(
        [
            "--episodes",
            "1",
            "--max-timesteps",
            "1",
            "--summary-format",
            "json",
            "--summary-file",
            str(output_path),
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    written = output_path.read_text()
    assert written.strip().startswith("{")
    payload = json.loads(captured.out)
    assert "extensions" in payload


def test_cli_loads_environment_config_from_file(tmp_path):
    config_path = tmp_path / "env.toml"
    config_path.write_text("""
width = 400
height = 300
num_asteroids = 1
max_timesteps = 2
player_speed = 6
asteroid_speed = 4
asteroid_radius = 10
seed = 5
""")
    exit_code = main(["--episodes", "1", "--config", str(config_path), "--quiet"])
    assert exit_code == 0


def test_render_summary_with_extension_reports():
    collector = TelemetryCollector()
    collector.reset()
    event = EnvEvent(type=EnvEventType.EPISODE_END, timestep=1, payload={"reward": 1.0})
    collector.on_event(EnvEvent(type=EnvEventType.RESET, timestep=0, payload={}))
    collector.on_event(
        EnvEvent(type=EnvEventType.STEP, timestep=1, payload={"reward": 1.0})
    )
    collector.on_event(event)
    output = render_summary(collector, extension_reports={"custom": {"value": 1}})
    assert "Extensions" in output


def test_trace_recorder_writes_file(tmp_path):
    recorder = TraceRecorder()
    recorder.on_event(EnvEvent(type=EnvEventType.RESET, timestep=0, payload={}))
    recorder.on_event(
        EnvEvent(type=EnvEventType.EPISODE_END, timestep=1, payload={"reward": 1.0})
    )
    trace_path = tmp_path / "trace.json"
    recorder.write(trace_path)
    content = json.loads(trace_path.read_text())
    assert len(content["events"]) == 2
