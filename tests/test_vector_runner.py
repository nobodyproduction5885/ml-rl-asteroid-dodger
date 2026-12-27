"""Tests for synchronous single-agent and multi-agent vector execution."""

from __future__ import annotations

import numpy as np
import pytest

from src.asteroid_game.vector_runner import SynchronousVectorEnv


class SingleAgentEnv:
    def __init__(self, offset: int = 0) -> None:
        self.offset = offset

    def reset(self):
        return np.array([self.offset], dtype=np.float32)

    def step(self, action: int):
        return self.reset() + action, float(action), bool(action), {"action": action}


class MultiAgentEnv(SingleAgentEnv):
    def step(self, action: int, second_action: int):
        total = action + second_action
        return self.reset() + total, (action, second_action), False, {"sum": total}


def test_synchronous_vector_env_single_agent() -> None:
    vector = SynchronousVectorEnv(SingleAgentEnv, num_envs=2, offset=2)

    assert vector.reset().tolist() == [[2.0], [2.0]]
    observations, rewards, dones, infos = vector.step([0, 1])

    assert observations.tolist() == [[2.0], [3.0]]
    assert rewards.tolist() == [0.0, 1.0]
    assert dones.tolist() == [False, True]
    assert infos == [{"action": 0}, {"action": 1}]


def test_synchronous_vector_env_multi_agent() -> None:
    vector = SynchronousVectorEnv(MultiAgentEnv, num_envs=1, multi_agent=True)

    with pytest.raises(ValueError):
        vector.step([1])

    observations, rewards, dones, infos = vector.step([1], [2])
    assert observations.tolist() == [[3.0]]
    assert rewards.tolist() == [[1, 2]]
    assert dones.tolist() == [False]
    assert infos == [{"sum": 3}]
