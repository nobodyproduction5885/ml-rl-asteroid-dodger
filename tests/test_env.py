"""Regression tests for the headless Asteroid Dodger environment."""

from random import Random

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    from src.asteroid_game import mini_numpy as np
import pytest

from src.asteroid_game.config import EnvironmentConfig
from src.asteroid_game.env import Asteroid, AsteroidDodgerEnv
from src.asteroid_game.observability import EnvEventType


def test_reset_state_shape():
    env = AsteroidDodgerEnv(num_asteroids=3)
    s = env.reset()
    assert isinstance(s, np.ndarray)
    assert s.shape == (1 + 2 * 3,)


def test_step_returns_expected_types():
    env = AsteroidDodgerEnv(num_asteroids=2)
    env.reset()
    s, r, done, info = env.step(0)
    assert isinstance(s, np.ndarray)
    assert isinstance(r, (int, float, np.floating))
    assert isinstance(done, bool)
    assert isinstance(info, dict)
    assert "timestep" in info


def test_collision_ends_episode():
    env = AsteroidDodgerEnv(num_asteroids=1)
    env.reset()
    env.asteroids[0].x = env.player_x + env.player_width // 2
    env.asteroids[0].y = env.player_y
    s, r, done, _ = env.step(0)
    assert done is True
    assert r == -100.0


def test_invalid_action_raises_value_error():
    env = AsteroidDodgerEnv()
    with pytest.raises(ValueError):
        env.step(5)


def test_seed_and_rng_are_mutually_exclusive():
    with pytest.raises(ValueError):
        AsteroidDodgerEnv(rng=Random(42), seed=123)


def test_state_is_normalised():
    env = AsteroidDodgerEnv(num_asteroids=2, seed=1)
    state = env.reset()
    assert np.all(state >= 0.0)
    assert np.all(state <= 1.0)


def test_asteroid_normalised_coordinates():
    asteroid = Asteroid(x=200, y=100)
    x_norm, y_norm = asteroid.normalised_coordinates(width=400, height=200)
    assert x_norm == pytest.approx(0.5)
    assert y_norm == pytest.approx(0.5)


def test_sample_actions_are_valid():
    env = AsteroidDodgerEnv(seed=123)
    actions = env.sample_actions(batch_size=5)
    assert len(actions) == 5
    assert set(actions).issubset(set(AsteroidDodgerEnv.VALID_ACTIONS))


def test_rng_integers_bounds():
    env = AsteroidDodgerEnv(seed=0)
    value = env._rng_integers(1, 3)
    assert 1 <= value <= 3


def test_observation_size_matches_expected_length():
    env = AsteroidDodgerEnv(num_asteroids=4)
    assert env.observation_size() == 1 + 2 * 4


def test_get_state_returns_copy():
    env = AsteroidDodgerEnv(num_asteroids=1, seed=5)
    state_a = env.reset()
    state_b = env.get_state()
    assert state_a is not state_b
    # mutate returned array and ensure the env buffer is unaffected
    state_b[0] = 0.0
    later_state, *_ = env.step(0)
    assert later_state[0] != 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"width": 0},
        {"height": -1},
        {"num_asteroids": 0},
        {"max_timesteps": 0},
        {"player_speed": 0},
        {"asteroid_speed": -5},
        {"asteroid_radius": 0},
    ],
)
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        AsteroidDodgerEnv(**kwargs)


def test_listener_registration_and_events():
    class Recorder:
        def __init__(self) -> None:
            self.events = []

        def on_event(self, event):
            self.events.append(event.type)

    recorder = Recorder()
    env = AsteroidDodgerEnv(
        num_asteroids=1, max_timesteps=1, seed=42, listeners=[recorder]
    )
    env.reset()
    env.step(0)

    assert EnvEventType.RESET in recorder.events
    assert EnvEventType.STEP in recorder.events
    assert EnvEventType.EPISODE_END in recorder.events


def test_environment_from_config_customises_parameters():
    config = EnvironmentConfig(
        width=640,
        height=480,
        num_asteroids=2,
        max_timesteps=42,
        player_speed=7,
        asteroid_speed=5,
        asteroid_radius=15,
        seed=12,
    )
    env = AsteroidDodgerEnv.from_config(config)
    assert env.width == 640
    assert env.height == 480
    assert env.num_asteroids == 2
    assert env.max_timesteps == 42
    assert env.player_speed == 7
    assert env.asteroid_speed == 5
    assert env.asteroid_radius == 15
    assert env._rng is not None
