"""Tests covering the lightweight NumPy compatibility layer."""

from __future__ import annotations

from src.asteroid_game import mini_numpy as np


def test_zeros_clip_and_size():
    arr = np.zeros(4, dtype=np.float32)
    assert arr.size == 4
    arr[0] = 2.5
    clipped = np.clip(arr, 0.0, 1.0)
    assert clipped[0] == 1.0


def test_stack_and_comparisons():
    a = np.asarray([0.1, 0.2], dtype=np.float32)
    b = np.asarray([0.3, 0.4], dtype=np.float32)
    stacked = np.stack([a, b], dtype=np.float32)
    assert stacked.shape == (2, 2)
    assert np.all(stacked >= 0.0)
    assert np.all(stacked <= 1.0)
