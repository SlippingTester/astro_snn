"""Hand-coded 8x8 паттерны и утилиты для SNAN-протокола (Этап 8).

A0: заглушки. Реальное содержимое (PATTERNS, утилиты) добавляется в A1.
"""
from __future__ import annotations

import numpy as np
import torch


PATTERNS: dict[str, np.ndarray] = {}


def to_input_vector(pattern: np.ndarray) -> torch.Tensor:
    """Конвертирует 8x8 паттерн в (64,) вектор для входа сети."""
    raise NotImplementedError("A1 not yet implemented")


def pattern_density(pattern: np.ndarray) -> float:
    """Доля активных пикселей."""
    raise NotImplementedError("A1 not yet implemented")


def pairwise_overlap(p1: np.ndarray, p2: np.ndarray) -> float:
    """IoU между паттернами."""
    raise NotImplementedError("A1 not yet implemented")


def hamming_distance(p1: np.ndarray, p2: np.ndarray) -> int:
    """Число различающихся пикселей."""
    raise NotImplementedError("A1 not yet implemented")
