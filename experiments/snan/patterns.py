"""Hand-coded 8x8 паттерны и утилиты для SNAN-протокола (Этап 8).

Состав: 5 букв (K, X, U, E, A) + 5 цифр (0, 1, 2, 4, 7).
Выбор цифр отличается от плана внедрения (5,7,3,8,9) — обоснование в
TASK_etap_8_recon.md §1.2. Hand-calibration даёт max попарный overlap
~43% и min Hamming distance 12 пикселей.

PATTERNS — словарь {name: np.ndarray shape (8, 8) dtype int8 в {0, 1}}.
Порядок ключей фиксирован (по словарю PATTERNS_RAW).
"""
from __future__ import annotations

import numpy as np
import torch


PATTERNS_RAW: dict[str, list[str]] = {
    "K": [
        "#......#",
        "#.....#.",
        "#....#..",
        "#...#...",
        "#..#....",
        "#.#.....",
        "##......",
        "#.......",
    ],
    "X": [
        "#......#",
        ".#....#.",
        "..#..#..",
        "...##...",
        "...##...",
        "..#..#..",
        ".#....#.",
        "#......#",
    ],
    "U": [
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        "#......#",
        ".#....#.",
        "..####..",
    ],
    "E": [
        "######..",
        "#.......",
        "#.......",
        "####....",
        "#.......",
        "#.......",
        "#.......",
        "######..",
    ],
    "A": [
        "...##...",
        "..#..#..",
        ".#....#.",
        "#......#",
        "########",
        "#......#",
        "#......#",
        "#......#",
    ],
    "0": [
        "..####..",
        ".######.",
        "##....##",
        "#......#",
        "#......#",
        "##....##",
        ".######.",
        "..####..",
    ],
    "1": [
        "...##...",
        "..###...",
        ".#.##...",
        "...##...",
        "...##...",
        "...##...",
        "...##...",
        ".######.",
    ],
    "2": [
        ".######.",
        "#......#",
        "......#.",
        ".....#..",
        "....#...",
        "...#....",
        ".##.....",
        "########",
    ],
    "4": [
        "#......#",
        "#......#",
        "#......#",
        "########",
        ".......#",
        ".......#",
        ".......#",
        ".......#",
    ],
    "7": [
        "########",
        "......#.",
        ".....#..",
        "....#...",
        "...#....",
        "..#.....",
        ".#......",
        "#.......",
    ],
}


def _raw_to_array(raw: list[str]) -> np.ndarray:
    """Конвертирует список из 8 строк длины 8 в np.ndarray (8, 8) int8."""
    if len(raw) != 8:
        raise ValueError(f"pattern must have 8 rows, got {len(raw)}")
    rows = []
    for r in raw:
        if len(r) != 8:
            raise ValueError(f"row must have 8 chars, got {len(r)}: {r!r}")
        rows.append([1 if c == "#" else 0 for c in r])
    return np.array(rows, dtype=np.int8)


PATTERNS: dict[str, np.ndarray] = {
    name: _raw_to_array(raw) for name, raw in PATTERNS_RAW.items()
}


def to_input_vector(pattern: np.ndarray) -> torch.Tensor:
    """Конвертирует 8x8 паттерн в (64,) float-вектор для входа сети.

    Mapping: ``input_neuron[i*8 + j] ↔ pattern_pixel[i, j]``.
    Активный пиксель → 1.0, неактивный → 0.0. Используется как маска
    интенсивности для Poisson-генератора (см. ``experiments/snan/cue.py``).
    """
    if pattern.shape != (8, 8):
        raise ValueError(f"pattern must be (8, 8), got {pattern.shape}")
    return torch.from_numpy(pattern.astype(np.float32).flatten())


def pattern_density(pattern: np.ndarray) -> float:
    """Доля активных пикселей."""
    return float(pattern.sum()) / pattern.size


def pairwise_overlap(p1: np.ndarray, p2: np.ndarray) -> float:
    """IoU между паттернами: |A ∩ B| / |A ∪ B|.

    Возвращает 0.0, если оба паттерна пусты (избегаем 0/0).
    """
    a = p1.astype(bool)
    b = p2.astype(bool)
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    intersection = int(np.logical_and(a, b).sum())
    return intersection / union


def hamming_distance(p1: np.ndarray, p2: np.ndarray) -> int:
    """Число различающихся пикселей (XOR)."""
    return int(np.logical_xor(p1.astype(bool), p2.astype(bool)).sum())
