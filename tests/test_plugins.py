"""Tests for the plugin loader utilities."""

from __future__ import annotations

import sys
import types

import pytest

from src.asteroid_game.env import AsteroidDodgerEnv
from src.asteroid_game.plugins import PluginLoadError, load_agent_plugin


def test_load_agent_plugin_from_factory(monkeypatch):
    module = types.ModuleType("fake_plugin")

    def factory(*, env):
        from src.asteroid_game.agents import RandomAgent

        assert isinstance(env, AsteroidDodgerEnv)
        return RandomAgent()

    module.factory = factory
    monkeypatch.setitem(sys.modules, "fake_plugin", module)

    env = AsteroidDodgerEnv(num_asteroids=1, max_timesteps=1, seed=0)
    agent = load_agent_plugin("fake_plugin:factory", env=env)
    from src.asteroid_game.agents import RandomAgent

    assert isinstance(agent, RandomAgent)


def test_load_agent_plugin_missing_attribute(monkeypatch):
    module = types.ModuleType("missing_plugin")
    monkeypatch.setitem(sys.modules, "missing_plugin", module)

    with pytest.raises(PluginLoadError):
        load_agent_plugin("missing_plugin:unknown")


def test_load_agent_plugin_invalid_return(monkeypatch):
    module = types.ModuleType("bad_plugin")

    def factory(**_kwargs):
        return object()

    module.factory = factory
    monkeypatch.setitem(sys.modules, "bad_plugin", module)

    env = AsteroidDodgerEnv(num_asteroids=1, max_timesteps=1, seed=7)
    with pytest.raises(PluginLoadError):
        load_agent_plugin("bad_plugin:factory", env=env)
