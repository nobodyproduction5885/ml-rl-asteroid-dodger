"""Unit tests for the torch-backed agent wrappers."""

from __future__ import annotations

from typing import Any, Callable

try:  # pragma: no cover - prefer real numpy
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover
    from src.asteroid_game import mini_numpy as np
import pytest

from src.asteroid_game.agents import TorchDQNAgent


def _build_model_factory(torch_module: Any) -> Callable[[int, int], Any]:
    """Create a tiny linear network factory for use in the tests."""

    def model_factory(input_dim: int, output_dim: int):
        class DummyNet(torch_module.nn.Module):
            """Minimal network used to test wrapper behaviour."""

            def __init__(self) -> None:
                super().__init__()
                self.linear = torch_module.nn.Linear(input_dim, output_dim)

            def forward(self, x):
                return self.linear(x)

        return DummyNet()

    return model_factory


def test_torch_agent_sets_eval_mode_and_selects_action() -> None:
    """The wrapper should ensure models run in eval mode and produce actions."""

    torch = pytest.importorskip("torch")
    factory = _build_model_factory(torch)

    agent = TorchDQNAgent(factory, input_dim=3, output_dim=2, device="cpu")
    assert agent.model is not None
    assert agent.model.training is False

    action = agent.select_action(np.zeros(3, dtype=np.float32))
    assert action in (0, 1)


def test_torch_agent_load_keeps_eval_mode(tmp_path) -> None:
    """Loading a checkpoint should maintain evaluation mode semantics."""

    torch = pytest.importorskip("torch")
    factory = _build_model_factory(torch)

    agent = TorchDQNAgent(factory, input_dim=3, output_dim=2, device="cpu")
    assert agent.model is not None

    path = tmp_path / "model.pth"
    torch.save(agent.model.state_dict(), path)

    agent.model.train()
    assert agent.model.training is True

    agent.load(str(path))

    assert agent.model.training is False
    # TODO[P3][8h] - Add coverage for GPU-specific device handling when CI exposes CUDA.
