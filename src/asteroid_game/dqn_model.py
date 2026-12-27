"""Deep-Q learning components used for the Asteroid Dodger agents."""

from __future__ import annotations

import math
import random
from collections import deque
from dataclasses import dataclass
from random import Random
from typing import Deque, Iterable, Optional, Protocol, Tuple

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    from . import mini_numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.nn.utils import clip_grad_norm_


class _ScalarLogger(Protocol):
    """Minimal interface for TensorBoard-like scalar logging."""

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None: ...


class DQN(nn.Module):
    """Three-layer fully-connected network used by :class:`DQNAgent`."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute the Q-values for a batch of observations."""

        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


@dataclass(frozen=True)
class Transition:
    """Container for a single experience tuple stored in the replay buffer."""

    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool


class ReplayBuffer:
    """Fixed-size buffer that stores transitions for experience replay."""

    def __init__(self, capacity: int, rng: Optional[Random] = None) -> None:
        """Initialise the buffer with an optional deterministic sampler."""

        self.capacity = capacity
        self.buffer: Deque[Transition] = deque(maxlen=capacity)
        self._rng: Optional[Random] = rng

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        """Store a new experience tuple, normalising data types."""

        processed_state = np.asarray(state, dtype=np.float32)
        processed_next_state = np.asarray(next_state, dtype=np.float32)
        self.buffer.append(
            Transition(
                state=processed_state,
                action=int(action),
                reward=float(reward),
                next_state=processed_next_state,
                done=bool(done),
            )
        )

    def sample(
        self, batch_size: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return ``batch_size`` random transitions from the buffer."""

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Cannot sample batch_size={batch_size} from replay buffer "
                f"with only {len(self.buffer)} transitions"
            )

        sampler = self._rng.sample if self._rng is not None else random.sample
        batch = sampler(self.buffer, batch_size)
        states = np.stack([transition.state for transition in batch], dtype=np.float32)
        actions = np.asarray(
            [transition.action for transition in batch], dtype=np.int64
        )
        rewards = np.asarray(
            [transition.reward for transition in batch], dtype=np.float32
        )
        next_states = np.stack(
            [transition.next_state for transition in batch], dtype=np.float32
        )
        dones = np.asarray([transition.done for transition in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        """Return the number of stored transitions."""

        return len(self.buffer)

    def __iter__(self) -> Iterable[Transition]:
        return iter(self.buffer)


class EpsilonScheduler:
    """Exponentially decaying epsilon schedule used for exploration."""

    def __init__(self, start: float, final: float, decay: float) -> None:
        if start < 0 or final < 0:
            raise ValueError("Epsilon values must be non-negative")
        self.start = float(start)
        self.final = float(final)
        self.decay = float(decay)

    def value(self, step: int) -> float:
        """Return the epsilon value for a given training ``step``."""

        if step < 0:
            raise ValueError("step must be non-negative")
        if self.decay <= 0:
            return self.final
        delta = self.start - self.final
        return self.final + delta * math.exp(-step / self.decay)


class DQNAgent:
    """Classic Deep-Q agent used in the single-player training pipeline."""

    def __init__(
        self,
        env,
        num_episodes: int = 500,
        batch_size: int = 32,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_final: float = 0.01,
        epsilon_decay: float = 500,
        target_update: int = 10,
        replay_buffer_capacity: int = 10000,
        lr: float = 1e-3,
        writer: Optional[_ScalarLogger] = None,
        max_grad_norm: Optional[float] = None,
        min_buffer_size: Optional[int] = None,
        seed: Optional[int] = None,
        device: Optional[str] = None,
        epsilon_scheduler: Optional[EpsilonScheduler] = None,
        save_path: str = "best_dqn_model.pth",
    ) -> None:
        """Configure the agent with environment hooks and hyper-parameters."""

        self.env = env
        self.num_episodes = num_episodes
        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_final = epsilon_final
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update

        self._rng = Random()
        self.seed = seed
        if seed is not None:
            self._seed_everything(seed)

        self.replay_buffer = ReplayBuffer(replay_buffer_capacity, rng=self._rng)
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)

        self.input_dim = 1 + 2 * self.env.num_asteroids
        self.output_dim = 3
        self.policy_net = DQN(self.input_dim, self.output_dim).to(self.device)
        self.target_net = DQN(self.input_dim, self.output_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)

        self.best_reward = -float("inf")
        self.episode_rewards = []
        self.writer = writer
        self.updates = 0
        self.max_grad_norm = max_grad_norm
        self.total_env_steps = 0
        self.min_buffer_size = max(1, min_buffer_size or batch_size)
        self._epsilon_scheduler = epsilon_scheduler or EpsilonScheduler(
            epsilon_start, epsilon_final, epsilon_decay
        )
        self.save_path = save_path

    def _log_scalar(self, tag: str, value: float, step: int) -> None:
        if self.writer is None:
            return
        try:
            self.writer.add_scalar(tag, value, step)
        except Exception:
            pass

    def _seed_everything(self, seed: int) -> None:
        """Seed Python, NumPy, and torch RNGs for reproducibility."""

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():  # pragma: no cover - CUDA not available in CI
            torch.cuda.manual_seed_all(seed)
        self._rng.seed(seed)

    def _should_update(self) -> bool:
        """Return whether enough experiences exist for a gradient step."""

        required = max(self.min_buffer_size, self.batch_size)
        return len(self.replay_buffer) >= required

    def epsilon(self, episode_index: int) -> float:
        return self._epsilon_scheduler.value(episode_index)

    def select_action(self, state: np.ndarray, epsilon: float) -> int:
        """Select an action via epsilon-greedy exploration."""

        if self._rng.random() < epsilon:
            return self._rng.randrange(self.output_dim)
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(q_values.max(1)[1].item())

    def update(self) -> Optional[float]:
        """Perform a single optimisation step, returning the loss when executed."""

        if not self._should_update():
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )
        states = torch.from_numpy(states).to(self.device)
        actions = torch.from_numpy(actions).to(self.device)
        rewards = torch.from_numpy(rewards).to(self.device)
        next_states = torch.from_numpy(next_states).to(self.device)
        dones = torch.from_numpy(dones).to(self.device)

        q_values = self.policy_net(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
        next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
        expected_q_value = rewards + self.gamma * next_q_values * (1 - dones)

        loss = F.mse_loss(q_value, expected_q_value.detach())
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if self.max_grad_norm is not None:
            clip_grad_norm_(self.policy_net.parameters(), self.max_grad_norm)
        self.optimizer.step()

        self.updates += 1
        self._log_scalar("loss/update", float(loss.item()), self.updates)
        return float(loss.item())

    def train(self) -> None:
        """Run the full episodic training loop printing progress to stdout."""

        for episode in range(self.num_episodes):
            state = self.env.reset()
            episode_reward = 0
            done = False
            step = 0

            epsilon = self.epsilon(episode)

            while not done:
                action = self.select_action(state, epsilon)
                next_state, reward, done, _ = self.env.step(action)
                self.replay_buffer.push(state, action, reward, next_state, done)
                state = next_state
                episode_reward += reward
                step += 1
                self.total_env_steps += 1

                self.update()

            self.episode_rewards.append(episode_reward)
            self._log_scalar("reward/episode", float(episode_reward), episode)
            print(
                f"Episode: {episode:3d}, Reward: {int(episode_reward):4d}, "
                f"Steps: {step:3d}, Epsilon: {epsilon:.3f}"
            )

            if episode % self.target_update == 0:
                self.target_net.load_state_dict(self.policy_net.state_dict())

            if episode_reward > self.best_reward:
                self.best_reward = episode_reward
                torch.save(self.policy_net.state_dict(), self.save_path)
                print(f"  New best model saved with reward {self.best_reward}!")
