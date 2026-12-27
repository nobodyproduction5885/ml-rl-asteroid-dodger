"""Tests for the observability helpers and telemetry collector."""

from __future__ import annotations

from src.asteroid_game.env import AsteroidDodgerEnv
from src.asteroid_game.health import readiness_probe
from src.asteroid_game.observability import TelemetryCollector


def test_telemetry_collector_tracks_episode_metrics():
    env = AsteroidDodgerEnv(num_asteroids=1, max_timesteps=5, seed=7)
    collector = TelemetryCollector()
    env.register_listener(collector)

    env.reset()
    env.asteroids[0].x = env.player_x + env.player_width // 2
    env.asteroids[0].y = env.player_y

    _state, reward, done, info = env.step(0)
    assert done is True
    assert reward < 0
    assert info["termination_reason"] == "collision"

    episodes = collector.episodes
    assert len(episodes) == 1
    summary = episodes[0]
    assert summary.timesteps == 1
    assert summary.collisions == 1
    assert summary.total_reward == reward
    aggregate = collector.aggregate()
    assert aggregate["episodes"] == 1
    assert aggregate["timesteps"] == 1
    assert aggregate["best_reward"] == reward
    assert aggregate["worst_reward"] == reward
    assert aggregate["max_episode_length"] == 1


def test_telemetry_handles_timeouts():
    env = AsteroidDodgerEnv(num_asteroids=1, max_timesteps=2, seed=1)
    collector = TelemetryCollector()
    env.register_listener(collector)

    env.reset()
    for _ in range(2):
        _state, reward, done, info = env.step(0)

    assert done is True
    assert info["termination_reason"] == "timeout"
    assert collector.episodes[0].termination_reason == "timeout"


def test_readiness_probe_reports_success():
    report = readiness_probe(num_asteroids=1, max_timesteps=10)
    assert report.healthy is True
    assert report.details["num_asteroids"] == 1


def test_telemetry_reset_clears_state():
    collector = TelemetryCollector()
    collector.reset()
    summary = collector.aggregate()
    assert summary["episodes"] == 0
    assert summary["truncated_episodes"] == 0


def test_readiness_probe_reports_failure():
    report = readiness_probe(width=0)
    assert report.healthy is False
