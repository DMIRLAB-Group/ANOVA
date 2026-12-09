"""Shared treatment assignment and response basis."""
from __future__ import annotations
from typing import Tuple
import numpy as np
Block = Tuple[int, ...]
def _as_2d(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=float)
    return value[None, :] if value.ndim == 1 else value
def cell_centered_basis(t: np.ndarray) -> np.ndarray:
    return np.sqrt(2.0) * np.cos(2.0 * np.pi * np.asarray(t, dtype=float))

def adjacent_pairs(t_dim: int) -> Tuple[Block, ...]:
    return tuple(((j, j + 1) for j in range(int(t_dim) - 1)))

def assignment_scores(x: np.ndarray, t_dim: int) -> np.ndarray:
    x = _as_2d(x)
    alternating = np.where(np.arange(int(t_dim) - 1) % 2 == 0, -1.0, 1.0)
    return 0.5 * (x[:, [0]] + x[:, [1]] * alternating[None, :])

def sign_probabilities(x: np.ndarray, t_dim: int, rho: float) -> np.ndarray:
    probabilities = 0.5 + 0.5 * float(rho) * assignment_scores(x, t_dim)
    return np.clip(probabilities, 0.0, 1.0)

def parity_factor(x: np.ndarray) -> np.ndarray:
    x = _as_2d(x)
    return np.where(x[:, 2] >= 0.0, 1.0, -1.0)

