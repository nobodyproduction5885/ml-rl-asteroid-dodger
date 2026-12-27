"""Adversarial multi-agent variant of the Asteroid Dodger environment."""

from __future__ import annotations

import os
import random
from collections import deque
from typing import Deque, List, Optional, Tuple

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    from . import mini_numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


class MultiBallAdversarialAsteroidDodgerEnv:
    """Two-player environment where an adversary steers falling asteroids."""

    def __init__(self, num_balls: int = 3):
        self.width = 800
        self.height = 600
        self.player_width = 50
        self.player_height = 40
        self.player_speed = 5
        self.ball_radius = 20
        self.ball_speed_y = 3
        self.ball_speed_adv = 5
        self.max_timesteps = 500
        self.num_balls = num_balls
        self.reset()

    def reset(self) -> np.ndarray:
        """Reset the environment and return the initial observation."""

        self.player_x = self.width // 2 - self.player_width // 2
        self.player_y = self.height - self.player_height - 10
        self.balls: List[dict] = []
        for _ in range(self.num_balls):
            x = random.randint(self.ball_radius, self.width - self.ball_radius)
            y = random.randint(-self.height, -self.ball_radius)
            self.balls.append({"x": x, "y": y})
        self.timestep = 0
        return self.get_state()

    def get_state(self) -> np.ndarray:
        """Return a normalised concatenation of player and ball positions."""

        state = [self.player_x / self.width]
        for ball in self.balls:
            state.append(ball["x"] / self.width)
            state.append(ball["y"] / self.height)
        return np.array(state, dtype=np.float32)

    def step(self, player_action: int, adversary_action: int):
        """Advance the environment using the player and adversary actions."""

        if player_action == 1:
            self.player_x -= self.player_speed
        elif player_action == 2:
            self.player_x += self.player_speed
        self.player_x = np.clip(self.player_x, 0, self.width - self.player_width)

        collision = False
        for ball in self.balls:
            if adversary_action == 1:
                ball["x"] -= self.ball_speed_adv
            elif adversary_action == 2:
                ball["x"] += self.ball_speed_adv
            ball["x"] = int(
                np.clip(ball["x"], self.ball_radius, self.width - self.ball_radius)
            )
            ball["y"] += self.ball_speed_y
            if ball["y"] - self.ball_radius > self.height:
                ball["x"] = random.randint(
                    self.ball_radius, self.width - self.ball_radius
                )
                ball["y"] = -self.ball_radius
            if (self.player_x < ball["x"] < self.player_x + self.player_width) and (
                self.player_y
                < ball["y"] + self.ball_radius
                < self.player_y + self.player_height
            ):
                collision = True

        player_reward = 1 if not collision else -100
        adversary_reward = -1 if not collision else 100

        self.timestep += 1
        done = collision or (self.timestep >= self.max_timesteps)
        return self.get_state(), (player_reward, adversary_reward), done, {}


class DQN(nn.Module):
    """Light-weight MLP shared by both players in the adversarial training loop."""

    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


class ReplayBuffer:
    """Simple replay buffer used by the adversarial agents."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.buffer: Deque[Tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=capacity
        )

    def push(self, state, action, reward, next_state, done) -> None:
        """Append a transition tuple to the buffer."""

        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        """Sample a batch of transitions as stacked numpy arrays."""

        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.stack, zip(*batch))
        return state, action, reward, next_state, done

    def __len__(self) -> int:
        return len(self.buffer)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SimpleDQNAgent:
    """Minimal DQN agent shared by the player and adversary."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        lr: float = 1e-3,
        replay_buffer_capacity: int = 10000,
        gamma: float = 0.99,
    ):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.gamma = gamma
        self.policy_net = DQN(input_dim, output_dim).to(device)
        self.target_net = DQN(input_dim, output_dim).to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.replay_buffer = ReplayBuffer(replay_buffer_capacity)

    def select_action(self, state, epsilon: float) -> int:
        """Pick an action using epsilon-greedy exploration."""

        if random.random() < epsilon:
            return random.randrange(self.output_dim)
        state_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=device
        ).unsqueeze(0)
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        return int(q_values.max(1)[1].item())

    def update(self, batch_size: int) -> None:
        """Run a single optimisation step when enough data is available."""

        if len(self.replay_buffer) < batch_size:
            return
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            batch_size
        )
        states = torch.as_tensor(states, dtype=torch.float32, device=device)
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)
        next_states = torch.as_tensor(next_states, dtype=torch.float32, device=device)
        dones = torch.as_tensor(dones, dtype=torch.float32, device=device)

        q_values = self.policy_net(states)
        q_value = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        next_actions = self.policy_net(next_states).max(1)[1].unsqueeze(1)
        next_q_values = self.target_net(next_states).gather(1, next_actions).squeeze(1)
        expected_q_value = rewards + self.gamma * next_q_values * (1 - dones)

        loss = (q_value - expected_q_value.detach()).pow(2).mean()
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target(self) -> None:
        """Synchronise the target network with the policy network."""

        self.target_net.load_state_dict(self.policy_net.state_dict())


def train_agents(
    num_episodes_total: int = 500,
    batch_size: int = 32,
    epsilon_start: float = 1.0,
    epsilon_final: float = 0.01,
    epsilon_decay: float = 300,
    target_update: int = 10,
    num_envs: int = 8,
    num_balls: int = 3,
    resume_player_path: Optional[str] = None,
    resume_adversary_path: Optional[str] = None,
):
    """Jointly train player and adversary agents across a vectorised pool.

    Parameters
    ----------
    num_episodes_total:
        Total number of completed episodes across the vector runner.
    batch_size:
        Mini-batch size sampled from each agent's replay buffer.
    epsilon_start / epsilon_final / epsilon_decay:
        Parameters controlling the shared epsilon-greedy exploration schedule.
    target_update:
        Frequency (in global episodes) for synchronising target networks.
    num_envs:
        Number of parallel environments to simulate.
    num_balls:
        Number of falling asteroids in each environment instance.
    resume_player_path / resume_adversary_path:
        Optional checkpoints used to resume training.
    """
    envs = [
        MultiBallAdversarialAsteroidDodgerEnv(num_balls=num_balls)
        for _ in range(num_envs)
    ]
    input_dim = 1 + 2 * num_balls
    output_dim = 3

    player_agent = SimpleDQNAgent(input_dim, output_dim, lr=1e-3)
    adversary_agent = SimpleDQNAgent(input_dim, output_dim, lr=1e-3)

    if resume_player_path is not None and os.path.exists(resume_player_path):
        player_agent.policy_net.load_state_dict(
            torch.load(resume_player_path, map_location=device)
        )
        player_agent.update_target()
        print(f"Loaded player checkpoint from {resume_player_path}")
    if resume_adversary_path is not None and os.path.exists(resume_adversary_path):
        adversary_agent.policy_net.load_state_dict(
            torch.load(resume_adversary_path, map_location=device)
        )
        adversary_agent.update_target()
        print(f"Loaded adversary checkpoint from {resume_adversary_path}")

    states = [env.reset() for env in envs]
    episode_rewards_player = [0.0 for _ in range(num_envs)]
    episode_rewards_adversary = [0.0 for _ in range(num_envs)]
    dones = [False for _ in range(num_envs)]

    episodes_finished = 0
    global_episode = 0

    while episodes_finished < num_episodes_total:
        epsilon = epsilon_final + (epsilon_start - epsilon_final) * np.exp(
            -global_episode / epsilon_decay
        )

        for i, env in enumerate(envs):
            if not dones[i]:
                player_action = player_agent.select_action(states[i], epsilon)
                adversary_action = adversary_agent.select_action(states[i], epsilon)

                next_state, (player_reward, adversary_reward), done, _ = env.step(
                    player_action, adversary_action
                )

                player_agent.replay_buffer.push(
                    states[i], player_action, player_reward, next_state, done
                )
                adversary_agent.replay_buffer.push(
                    states[i], adversary_action, adversary_reward, next_state, done
                )

                states[i] = next_state
                episode_rewards_player[i] += player_reward
                episode_rewards_adversary[i] += adversary_reward
                dones[i] = done

                if done:
                    print(
                        f"Env {i} finished an episode: "
                        f"Player Reward: {episode_rewards_player[i]:.1f}, "
                        f"Adversary Reward: {episode_rewards_adversary[i]:.1f}, "
                        f"Epsilon: {epsilon:.3f}"
                    )
                    states[i] = env.reset()
                    episode_rewards_player[i] = 0.0
                    episode_rewards_adversary[i] = 0.0
                    dones[i] = False
                    global_episode += 1
                    episodes_finished += 1

        player_agent.update(batch_size)
        adversary_agent.update(batch_size)

        if global_episode > 0 and global_episode % target_update == 0:
            player_agent.update_target()
            adversary_agent.update_target()
            os.makedirs("checkpoints", exist_ok=True)
            player_ckpt = f"checkpoints/player_agent_ep{global_episode}.pth"
            adversary_ckpt = f"checkpoints/adversary_agent_ep{global_episode}.pth"
            torch.save(player_agent.policy_net.state_dict(), player_ckpt)
            torch.save(adversary_agent.policy_net.state_dict(), adversary_ckpt)
            print(
                f"Checkpoint saved at global episode {global_episode} "
                f"to {player_ckpt} and {adversary_ckpt}."
            )

        if global_episode % target_update == 0 and global_episode > 0:
            avg_player_reward = np.mean(episode_rewards_player)
            avg_adv_reward = np.mean(episode_rewards_adversary)
            print(
                f"Global Episode {global_episode} - "
                f"Avg Player Reward: {avg_player_reward:.2f}, "
                f"Avg Adversary Reward: {avg_adv_reward:.2f}, Epsilon: {epsilon:.3f}"
            )

    torch.save(player_agent.policy_net.state_dict(), "final_player_agent.pth")
    torch.save(adversary_agent.policy_net.state_dict(), "final_adversary_agent.pth")
    print(
        "Training complete. Final models saved as "
        "'final_player_agent.pth' and 'final_adversary_agent.pth'."
    )

    return player_agent, adversary_agent
