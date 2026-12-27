"""Vectorised environment helpers used for batched evaluations."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    from . import mini_numpy as np


class SynchronousVectorEnv:
    """Run multiple environment instances in lock-step for quick experiments."""

    def __init__(
        self, env_cls, num_envs: int = 1, multi_agent: bool = False, **env_kwargs
    ):
        self.envs = [env_cls(**env_kwargs) for _ in range(num_envs)]
        self.num_envs = num_envs
        self.multi_agent = multi_agent

    def reset(self) -> np.ndarray:
        """Reset all environments and return a stacked observation array."""

        obs = [env.reset() for env in self.envs]
        return np.stack(obs)

    def step(
        self,
        actions: Sequence[int],
        second_actions: Optional[Sequence[int]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[dict]]:
        """Step all environments and return stacked results.

        Parameters
        ----------
        actions:
            Primary action for each environment.
        second_actions:
            Optional adversary actions for multi-agent environments.
        """

        if self.multi_agent and second_actions is None:
            raise ValueError("second_actions required for multi_agent environments")

        obs, rewards, dones, infos = [], [], [], []
        for i, env in enumerate(self.envs):
            if self.multi_agent:
                assert second_actions is not None  # for type checkers
                a1 = int(actions[i])
                a2 = int(second_actions[i])
                next_obs, reward_pair, done, info = env.step(a1, a2)
                rewards.append(reward_pair)
            else:
                a = int(actions[i])
                next_obs, reward, done, info = env.step(a)
                rewards.append(reward)
            obs.append(next_obs)
            dones.append(bool(done))
            infos.append(info)
        obs_array = np.stack(obs)
        rewards_array = np.array(rewards, dtype=object)
        dones_array = np.array(dones, dtype=bool)
        return obs_array, rewards_array, dones_array, infos
