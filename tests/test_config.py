"""Unit tests for the environment configuration helpers."""

from __future__ import annotations

import json

import pytest

from src.asteroid_game.config import EnvironmentConfig


def test_environment_config_validation_and_build(tmp_path):
    config = EnvironmentConfig(width=320, height=240, num_asteroids=2, max_timesteps=10)
    config.validate()
    env = config.build_environment()
    assert env.width == 320
    assert env.height == 240
    assert env.num_asteroids == 2
    assert env.max_timesteps == 10


def test_environment_config_with_overrides():
    config = EnvironmentConfig()
    updated = config.with_overrides(width=1024, seed=99, height=None)
    assert updated.width == 1024
    assert updated.seed == 99
    assert updated.height == config.height
    # ``with_overrides`` returns a new instance without mutating the original.
    assert updated is not config


@pytest.mark.parametrize("invalid_field", ["invalid", "episodes"])
def test_environment_config_with_overrides_rejects_unknown_fields(invalid_field):
    config = EnvironmentConfig()
    with pytest.raises(KeyError):
        config.with_overrides(**{invalid_field: 1})


@pytest.mark.parametrize(
    "field, value",
    [
        ("width", 0),
        ("height", -1),
        ("player_speed", 0),
        ("asteroid_speed", -3),
        ("asteroid_radius", 0),
    ],
)
def test_environment_config_validate_rejects_non_positive_values(field, value):
    config = EnvironmentConfig(**{field: value})
    with pytest.raises(ValueError):
        config.validate()


def test_environment_config_validate_checks_counts():
    config = EnvironmentConfig(num_asteroids=0)
    with pytest.raises(ValueError):
        config.validate()
    config = EnvironmentConfig(max_timesteps=0)
    with pytest.raises(ValueError):
        config.validate()


@pytest.mark.parametrize("suffix", [".json", ".toml"])
def test_environment_config_loads_from_file(tmp_path, suffix):
    path = tmp_path / f"config{suffix}"
    payload = {
        "width": 256,
        "height": 256,
        "num_asteroids": 1,
        "max_timesteps": 3,
        "player_speed": 6,
        "asteroid_speed": 4,
        "asteroid_radius": 12,
        "seed": 7,
    }
    if suffix == ".json":
        path.write_text(json.dumps(payload))
    else:
        body = "\n".join(f"{k} = {json.dumps(v)}" for k, v in payload.items())
        path.write_text(body)
    config = EnvironmentConfig.load(path)
    assert config.width == 256
    assert config.asteroid_radius == 12


def test_environment_config_to_mapping_round_trip():
    config = EnvironmentConfig(width=300, height=200, seed=21)
    mapping = config.to_mapping()
    assert mapping["width"] == 300
    restored = EnvironmentConfig.from_mapping(mapping)
    assert restored == config


def test_environment_config_load_missing_file(tmp_path):
    path = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        EnvironmentConfig.load(path)


def test_environment_config_load_rejects_unknown_suffix(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("{}")
    with pytest.raises(ValueError):
        EnvironmentConfig.load(path)


def test_environment_config_load_requires_mapping(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps([1, 2, 3]))
    with pytest.raises(TypeError):
        EnvironmentConfig.load(path)
