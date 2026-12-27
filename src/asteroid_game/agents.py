# pragma: simplecov-ignore-file
"""Agent abstractions and inference helpers used throughout the project."""

from __future__ import annotations

import importlib
import os
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional, Protocol

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    from . import mini_numpy as np


class _ModelFactory(Protocol):
    """Callable capable of building a model given input/output dimensions."""

    def __call__(self, input_dim: int, output_dim: int) -> "_TensorModule": ...


class _TensorModule(Protocol):
    """Subset of the ``torch.nn.Module`` API needed by the agent wrapper."""

    def to(self, device: Any) -> "_TensorModule": ...

    def eval(self) -> "_TensorModule": ...

    def __call__(self, tensor: Any) -> Any: ...

    def load_state_dict(self, state_dict: Any) -> None: ...


if TYPE_CHECKING:
    from torch.nn import Module


class AgentWrapper(ABC):
    """Base wrapper for policies that can act in :class:`AsteroidDodgerEnv`."""

    __slots__ = ("model",)

    def __init__(self) -> None:
        """Initialise the wrapper without loading a model."""

        self.model: Optional[_TensorModule] = None

    @abstractmethod
    def select_action(self, state: np.ndarray) -> int:
        """Return an action index for the given environment state."""

    @abstractmethod
    def load(self, path: str) -> None:
        """Load agent parameters from ``path``."""


class RandomAgent(AgentWrapper):
    """Baseline policy that samples uniformly at random."""

    def __init__(self, action_dim: int = 3):
        super().__init__()
        self.action_dim = action_dim

    def select_action(self, state: np.ndarray) -> int:
        """Ignore ``state`` and draw an action uniformly."""

        return int(np.random.randint(0, self.action_dim))

    def load(self, path: str) -> None:
        """Random policies are stateless and therefore ignore ``path``."""

        return None


class TorchDQNAgent(AgentWrapper):  # pragma: no cover - requires torch runtime
    """Wrapper around a torch model for inference-only DQN evaluation."""

    def __init__(
        self,
        model_cls: _ModelFactory,
        input_dim: int,
        output_dim: int,
        device: Optional[str] = None,
    ) -> None:
        """Build the torch model and prepare it for inference."""

        super().__init__()
        torch = self._import_torch()
        self.torch = torch
        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)
        model = model_cls(input_dim, output_dim)
        self.model = self._prepare_model(model)

    @staticmethod
    def _import_torch():
        """Import torch lazily so environments without it can import the package."""

        try:
            return importlib.import_module("torch")
        except ModuleNotFoundError as exc:
            raise RuntimeError("PyTorch is required for TorchDQNAgent") from exc

    def _prepare_model(
        self, model: "Module"
    ) -> _TensorModule:  # pragma: no cover - type narrowing
        prepared = model.to(self.device)
        # Explicitly switch to eval mode to prevent training-time layers
        # (Dropout/BatchNorm) from introducing stochasticity during inference.
        prepared.eval()
        return prepared  # type: ignore[return-value]

    def _ensure_model(self) -> _TensorModule:
        """Return the loaded model, raising if it has not been constructed."""

        if self.model is None:
            raise RuntimeError("TorchDQNAgent model has not been initialised")
        return self.model

    def select_action(self, state: np.ndarray) -> int:
        """Select the greedy action under the learned Q-values."""

        model = self._ensure_model()
        tensor = self.torch.as_tensor(
            state, dtype=self.torch.float32, device=self.device
        ).unsqueeze(0)
        with self.torch.no_grad():
            q_values = model(tensor)
        return int(q_values.argmax(1).item())

    def load(self, path: str) -> None:
        """Load a serialized state dictionary into the wrapped torch model."""

        model = self._ensure_model()
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        state_dict = self.torch.load(path, map_location=self.device)
        model.load_state_dict(state_dict)
        model.eval()
