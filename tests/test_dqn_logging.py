"""Regression tests covering the single-agent DQN implementation."""

from __future__ import annotations

import random
from typing import List, Tuple

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    from src.asteroid_game import mini_numpy as np
import pytest

pytest.importorskip("torch")

from src.asteroid_game.dqn_model import DQNAgent, EpsilonScheduler, ReplayBuffer
from src.asteroid_game.env import AsteroidDodgerEnv


class DummyWriter:
    """Test double that captures scalar logging calls."""

    def __init__(self) -> None:
        self.calls: List[Tuple[str, float, int]] = []

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:
        """Record the scalar invocation so assertions can inspect it."""

        self.calls.append((tag, scalar_value, global_step))


def test_dqn_agent_logs_single_scalar_per_update() -> None:
    """The agent should emit exactly one scalar per successful update."""

    pytest.importorskip("torch")

    env = AsteroidDodgerEnv(num_asteroids=1)
    agent = DQNAgent(env, num_episodes=1, batch_size=1, replay_buffer_capacity=4)
    writer = DummyWriter()
    agent.writer = writer

    state = env.reset()
    agent.replay_buffer.push(state, 0, 1.0, state, True)

    loss = agent.update()

    assert loss is not None
    assert len(writer.calls) == 1
    tag, _, step = writer.calls[0]
    assert tag == "loss/update"
    assert step == 1


def test_dqn_agent_requires_full_batch_before_logging() -> None:
    """No logging should occur until a complete batch is available."""

    env = AsteroidDodgerEnv(num_asteroids=1)
    agent = DQNAgent(env, num_episodes=1, batch_size=2, replay_buffer_capacity=4)
    writer = DummyWriter()
    agent.writer = writer

    state = env.reset()
    agent.replay_buffer.push(state, 0, 1.0, state, False)

    loss = agent.update()

    assert loss is None
    assert writer.calls == []


def test_dqn_agent_respects_min_buffer_size() -> None:
    """The warmup buffer size should guard against premature optimisation."""

    env = AsteroidDodgerEnv(num_asteroids=1)
    agent = DQNAgent(
        env,
        num_episodes=1,
        batch_size=2,
        replay_buffer_capacity=4,
        min_buffer_size=3,
    )
    writer = DummyWriter()
    agent.writer = writer

    state = env.reset()
    agent.replay_buffer.push(state, 0, 1.0, state, False)
    agent.replay_buffer.push(state, 1, 1.0, state, False)

    assert agent.update() is None
    assert writer.calls == []

    agent.replay_buffer.push(state, 2, 1.0, state, True)

    loss = agent.update()
    assert loss is not None
    assert len(writer.calls) == 1


def test_replay_buffer_normalizes_dtypes() -> None:
    """The replay buffer coerces transitions to the expected dtypes."""

    buffer = ReplayBuffer(capacity=4)
    state = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    next_state = np.array([4.0, 5.0, 6.0], dtype=np.float64)
    buffer.push(state, action=1, reward=1.5, next_state=next_state, done=False)

    sampled = buffer.sample(batch_size=1)

    states, actions, rewards, next_states, dones = sampled
    assert states.dtype == np.float32
    assert next_states.dtype == np.float32
    assert actions.dtype == np.int64
    assert rewards.dtype == np.float32
    assert dones.dtype == np.float32


def test_replay_buffer_sample_validations() -> None:
    """Sampling should guard against invalid batch sizes."""

    buffer = ReplayBuffer(capacity=2)
    buffer.push(
        np.zeros(1, dtype=np.float32), 0, 0.0, np.zeros(1, dtype=np.float32), False
    )

    with pytest.raises(ValueError):
        buffer.sample(0)

    with pytest.raises(ValueError):
        buffer.sample(2)


def test_dqn_agent_applies_gradient_clipping(monkeypatch) -> None:
    """Gradient clipping configuration should be honoured when provided."""

    torch = pytest.importorskip("torch")

    env = AsteroidDodgerEnv(num_asteroids=1)
    agent = DQNAgent(
        env,
        num_episodes=1,
        batch_size=1,
        replay_buffer_capacity=4,
        max_grad_norm=0.5,
    )

    state = env.reset()
    agent.replay_buffer.push(state, 0, 1.0, state, True)

    calls = {}

    def fake_clip(params, max_norm):
        calls["count"] = calls.get("count", 0) + 1
        calls["max_norm"] = max_norm
        return torch.tensor(0.0)

    monkeypatch.setattr("src.asteroid_game.dqn_model.clip_grad_norm_", fake_clip)

    agent.update()

    assert calls.get("count") == 1
    assert calls.get("max_norm") == 0.5


def test_replay_buffer_sampling_respects_rng_seed() -> None:
    """Replay buffer sampling should be deterministic under seeded RNGs."""

    state = np.array([1.0, 0.5], dtype=np.float32)
    next_state = np.array([0.0, -0.5], dtype=np.float32)

    rng1 = random.Random(1337)
    rng2 = random.Random(1337)

    buffer1 = ReplayBuffer(capacity=8, rng=rng1)
    buffer2 = ReplayBuffer(capacity=8, rng=rng2)

    for action in range(4):
        buffer1.push(
            state + action,
            action=action,
            reward=float(action),
            next_state=next_state - action,
            done=bool(action % 2),
        )
        buffer2.push(
            state + action,
            action=action,
            reward=float(action),
            next_state=next_state - action,
            done=bool(action % 2),
        )

    assert buffer1.sample(2)[0].tolist() == buffer2.sample(2)[0].tolist()
    # TODO[P3][6h] - Add coverage for heterogenous reward scales once
    # multi-env replay merges.


def test_epsilon_scheduler_monotonic_decay() -> None:
    """Scheduler values should monotonically approach the configured final epsilon."""

    scheduler = EpsilonScheduler(start=1.0, final=0.05, decay=200.0)
    samples = [scheduler.value(step) for step in range(0, 2001, 400)]

    assert samples[0] == pytest.approx(1.0)
    assert samples[-1] == pytest.approx(0.05, rel=0.2)
    assert all(a >= b for a, b in zip(samples, samples[1:]))
    # TODO[P2][5h] - Add tests around custom scheduler injection once
    # curriculum support lands.


def test_dqn_agent_seed_reproducibility():
    """Agents initialised with the same seed should behave identically."""

    pytest.importorskip("torch")

    env = AsteroidDodgerEnv(num_asteroids=1)
    agent1 = DQNAgent(
        env, num_episodes=1, batch_size=1, replay_buffer_capacity=4, seed=1234
    )
    agent2 = DQNAgent(
        env, num_episodes=1, batch_size=1, replay_buffer_capacity=4, seed=1234
    )

    state = np.zeros(agent1.input_dim, dtype=np.float32)

    action1 = agent1.select_action(state, epsilon=0.0)
    action2 = agent2.select_action(state, epsilon=0.0)

    assert action1 == action2


def test_dqn_agent_uses_custom_epsilon_scheduler():
    """Custom epsilon schedulers should be queried for every episode."""

    class DummyScheduler:
        def __init__(self) -> None:
            self.seen_steps = []

        def value(self, step: int) -> float:
            self.seen_steps.append(step)
            return 0.42

    env = AsteroidDodgerEnv(num_asteroids=1)
    scheduler = DummyScheduler()
    agent = DQNAgent(
        env,
        num_episodes=1,
        batch_size=1,
        replay_buffer_capacity=4,
        epsilon_scheduler=scheduler,
    )

    assert agent.epsilon(5) == pytest.approx(0.42)
    assert scheduler.seen_steps[-1] == 5


def test_epsilon_scheduler_decay_profile():
    """Decay profiles should smoothly decrease until approaching the final value."""

    scheduler = EpsilonScheduler(start=1.0, final=0.05, decay=50.0)
    values = [scheduler.value(step) for step in range(6)]

    assert values[0] == pytest.approx(1.0)
    assert values[-1] > 0.05
    assert all(curr >= nxt for curr, nxt in zip(values, values[1:]))

    flat_scheduler = EpsilonScheduler(start=0.5, final=0.1, decay=0.0)
    assert flat_scheduler.value(0) == pytest.approx(0.1)
    assert flat_scheduler.value(10) == pytest.approx(0.1)


def test_dqn_agent_honors_save_path(monkeypatch, tmp_path):
    """Saving should respect user-provided output paths during training."""

    pytest.importorskip("torch")

    env = AsteroidDodgerEnv(num_asteroids=1)
    save_path = tmp_path / "custom_model.pth"

    recorded = {}

    def fake_save(obj, path, *args, **kwargs):
        recorded["path"] = path

    monkeypatch.setattr("src.asteroid_game.dqn_model.torch.save", fake_save)

    agent = DQNAgent(
        env,
        num_episodes=1,
        batch_size=1,
        replay_buffer_capacity=4,
        save_path=str(save_path),
    )

    agent.train()

    assert recorded.get("path") == str(save_path)
    # TODO[P1][3h] - Mock a failure path to exercise error handling during
    # checkpoint saves.
