"""Focused tests for the adversarial environment and training components."""

from __future__ import annotations

import numpy as np
import torch

from src.asteroid_game import adver_dqn_asteroid_game as adversarial


def test_adversarial_environment_actions_respawn_collision_and_timeout(
    monkeypatch,
) -> None:
    monkeypatch.setattr(adversarial.random, "randint", lambda low, high: low)
    env = adversarial.MultiBallAdversarialAsteroidDodgerEnv(num_balls=1)

    assert env.reset().shape == (3,)

    env.player_x = 0
    env.balls[0] = {
        "x": env.ball_radius,
        "y": env.height + env.ball_radius + 1,
    }
    _, rewards, done, info = env.step(player_action=1, adversary_action=1)
    assert env.player_x == 0
    assert env.balls[0]["y"] == -env.ball_radius
    assert rewards == (1, -1)
    assert done is False
    assert info == {}

    env.player_x = env.width - env.player_width
    env.balls[0] = {
        "x": env.player_x + 1,
        "y": env.player_y - env.ball_radius + 1,
    }
    _, rewards, done, _ = env.step(player_action=2, adversary_action=2)
    assert env.player_x == env.width - env.player_width
    assert rewards == (-100, 100)
    assert done is True

    env.reset()
    env.timestep = env.max_timesteps - 1
    env.balls[0] = {"x": env.ball_radius, "y": 0}
    _, rewards, done, _ = env.step(player_action=0, adversary_action=0)
    assert rewards == (1, -1)
    assert done is True


def test_adversarial_network_replay_and_agent_update(monkeypatch) -> None:
    model = adversarial.DQN(input_dim=3, output_dim=3)
    assert model(torch.zeros((2, 3))).shape == (2, 3)

    buffer = adversarial.ReplayBuffer(capacity=4)
    state = np.zeros(3, dtype=np.float32)
    next_state = np.ones(3, dtype=np.float32)
    buffer.push(state, 0, 1.0, next_state, False)
    buffer.push(next_state, 1, -1.0, state, True)
    assert len(buffer) == 2
    assert len(buffer.sample(1)) == 5

    agent = adversarial.SimpleDQNAgent(
        input_dim=3, output_dim=3, replay_buffer_capacity=4
    )
    monkeypatch.setattr(adversarial.random, "random", lambda: 0.0)
    monkeypatch.setattr(adversarial.random, "randrange", lambda _: 2)
    assert agent.select_action(state, epsilon=1.0) == 2

    monkeypatch.setattr(adversarial.random, "random", lambda: 1.0)
    assert agent.select_action(state, epsilon=0.0) in (0, 1, 2)

    agent.update(batch_size=1)
    agent.replay_buffer.push(state, 0, 1.0, next_state, False)
    agent.update(batch_size=1)
    agent.update_target()
    assert all(
        torch.equal(policy, target)
        for policy, target in zip(
            agent.policy_net.parameters(), agent.target_net.parameters()
        )
    )


def test_train_agents_control_flow_without_training_or_artifacts(
    monkeypatch, tmp_path
) -> None:
    saves: list[str] = []

    class FakeBuffer:
        def push(self, *transition) -> None:
            assert len(transition) == 5

    class FakePolicy:
        def __init__(self) -> None:
            self.loaded = False

        def load_state_dict(self, state) -> None:
            self.loaded = True

        def state_dict(self):
            return {"weight": torch.tensor([1.0])}

    class FakeAgent:
        def __init__(self, *args, **kwargs) -> None:
            self.policy_net = FakePolicy()
            self.replay_buffer = FakeBuffer()
            self.target_updates = 0

        def select_action(self, state, epsilon) -> int:
            return 0

        def update(self, batch_size) -> None:
            assert batch_size == 1

        def update_target(self) -> None:
            self.target_updates += 1

    class FakeEnv:
        def __init__(self, num_balls) -> None:
            self.num_balls = num_balls

        def reset(self):
            return np.zeros(3, dtype=np.float32)

        def step(self, player_action, adversary_action):
            return self.reset(), (1, -1), True, {}

    monkeypatch.setattr(adversarial, "SimpleDQNAgent", FakeAgent)
    monkeypatch.setattr(adversarial, "MultiBallAdversarialAsteroidDodgerEnv", FakeEnv)
    monkeypatch.setattr(adversarial.os.path, "exists", lambda _: True)
    monkeypatch.setattr(adversarial.os, "makedirs", lambda *args, **kwargs: None)
    monkeypatch.setattr(adversarial.torch, "load", lambda *args, **kwargs: {})
    monkeypatch.setattr(
        adversarial.torch,
        "save",
        lambda state, path: saves.append(str(path)),
    )

    player, opponent = adversarial.train_agents(
        num_episodes_total=1,
        batch_size=1,
        target_update=1,
        num_envs=1,
        num_balls=1,
        resume_player_path=str(tmp_path / "player.pth"),
        resume_adversary_path=str(tmp_path / "opponent.pth"),
    )

    assert player.policy_net.loaded is True
    assert opponent.policy_net.loaded is True
    assert player.target_updates == 2
    assert opponent.target_updates == 2
    assert len(saves) == 4
