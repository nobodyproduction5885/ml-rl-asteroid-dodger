"""Unit tests for the gameplay state helpers used by the pygame front-end."""

from __future__ import annotations

import random

import pytest

from src.asteroid_game.game import (
    Asteroid,
    check_collisions,
    create_initial_state,
    get_player_rect,
    iter_asteroid_draw_data,
    move_player,
    resolve_direction,
    spawn_asteroid,
    step_game_state,
    update_asteroids,
)


def test_initial_state_positions_are_centralised() -> None:
    state = create_initial_state()
    assert pytest.approx(state.width / 2 - state.player_width / 2) == state.player_x
    expected_y = state.height - state.player_height - state.spawn_height_offset
    assert pytest.approx(expected_y) == state.player_y


def test_move_player_respects_boundaries() -> None:
    state = create_initial_state()
    move_player(state, -1, dt_seconds=10.0)
    assert state.player_x == 0
    move_player(state, 1, dt_seconds=10.0)
    assert state.player_x == state.width - state.player_width


def test_update_asteroids_scores_and_accelerates() -> None:
    state = create_initial_state()
    for _ in range(10):
        state.asteroids.append(
            Asteroid(x=100.0, y=state.height + state.asteroid_radius + 1)
        )
        update_asteroids(state, dt_seconds=0.0)
    assert state.score == 10
    assert state.asteroid_speed == pytest.approx(240.0)


def test_check_collisions_detects_overlap() -> None:
    state = create_initial_state()
    state.asteroids.append(
        Asteroid(
            x=state.player_x + state.player_width / 2,
            y=state.player_y + state.player_height / 2 - state.asteroid_radius,
        )
    )
    assert check_collisions(state) is True


def test_spawn_asteroid_with_seed_is_deterministic() -> None:
    state = create_initial_state()
    rng = random.Random(42)
    spawn_asteroid(state, rng=rng)
    assert len(state.asteroids) == 1
    asteroid = state.asteroids[0]
    assert state.asteroid_radius <= asteroid.x <= state.width - state.asteroid_radius
    assert asteroid.y == -state.asteroid_radius


def test_get_player_rect_and_draw_data_round_values() -> None:
    state = create_initial_state()
    state.player_x += 0.4
    state.player_y += 0.4
    state.asteroids.append(Asteroid(x=20.2, y=30.7))
    rect = get_player_rect(state)
    assert rect == (int(round(state.player_x)), int(round(state.player_y)), 50, 40)
    asteroid_draw = list(iter_asteroid_draw_data(state))
    assert asteroid_draw == [(20, 31, state.asteroid_radius)]


def test_step_game_state_combines_updates() -> None:
    state = create_initial_state()
    state.asteroids.append(Asteroid(x=0.0, y=0.0))
    collided = step_game_state(state, direction=0, dt_seconds=0.016)
    assert collided is False
    assert state.asteroids[0].y > 0.0


def test_resolve_direction_normalises_inputs() -> None:
    assert resolve_direction(False, False) == 0
    assert resolve_direction(True, False) == -1
    assert resolve_direction(False, True) == 1
    assert resolve_direction(True, True) == 0
