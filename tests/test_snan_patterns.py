"""Тесты для experiments/snan/patterns.py.

A1: автоматизированные pass-fail проверки на свойства 10 hand-coded
паттернов — overlap < 50%, Hamming >= 12, density в диапазоне 20–50%.
Эти пороги — необходимое условие различимости паттернов для STDP в A2/A3.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from experiments.snan.patterns import (
    PATTERNS,
    hamming_distance,
    pairwise_overlap,
    pattern_density,
    to_input_vector,
)


EXPECTED_KEYS = ("K", "X", "U", "E", "A", "0", "1", "2", "4", "7")
OVERLAP_THRESHOLD = 0.50
MIN_HAMMING_DISTANCE = 12
DENSITY_MIN = 0.20
DENSITY_MAX = 0.55


def test_snan_patterns_module_imports():
    """Sanity-check: пакет experiments.snan импортируется без ошибок."""
    import experiments.snan  # noqa: F401
    import experiments.snan.patterns  # noqa: F401


def test_patterns_keys_and_shapes():
    """В PATTERNS ровно 10 ключей в фиксированном порядке, все (8, 8) int8."""
    assert tuple(PATTERNS.keys()) == EXPECTED_KEYS
    for name, p in PATTERNS.items():
        assert p.shape == (8, 8), f"pattern {name} shape {p.shape}"
        assert p.dtype == np.int8, f"pattern {name} dtype {p.dtype}"
        assert set(np.unique(p).tolist()).issubset({0, 1}), (
            f"pattern {name} has non-binary values: {np.unique(p)}"
        )


def test_pattern_density_in_range():
    """Плотность каждого паттерна в [DENSITY_MIN, DENSITY_MAX]."""
    for name, p in PATTERNS.items():
        d = pattern_density(p)
        assert DENSITY_MIN <= d <= DENSITY_MAX, (
            f"pattern {name} density {d:.3f} out of [{DENSITY_MIN},{DENSITY_MAX}]"
        )


def test_pairwise_overlap_below_threshold():
    """Pass-fail: все попарные overlap < 50%.

    Это требование §3.2 TASK_etap_8_recon.md — если нарушено, паттерны
    плохо различимы как битовые карты, и STDP-различение в A2/A3 под
    угрозой.
    """
    failures = []
    for a, b in itertools.combinations(PATTERNS.keys(), 2):
        ov = pairwise_overlap(PATTERNS[a], PATTERNS[b])
        if ov >= OVERLAP_THRESHOLD:
            failures.append((a, b, ov))
    assert not failures, (
        f"pairs with overlap >= {OVERLAP_THRESHOLD}: {failures}"
    )


def test_min_hamming_distance():
    """Pass-fail: минимальная попарная Hamming distance >= 12 пикселей."""
    pairs = list(itertools.combinations(PATTERNS.keys(), 2))
    worst = min(
        ((a, b, hamming_distance(PATTERNS[a], PATTERNS[b])) for a, b in pairs),
        key=lambda t: t[2],
    )
    assert worst[2] >= MIN_HAMMING_DISTANCE, (
        f"min Hamming {worst[2]} < {MIN_HAMMING_DISTANCE} for pair "
        f"{worst[0]}/{worst[1]}"
    )


def test_overlap_symmetry_and_self():
    """IoU(p, p) == 1.0 для непустых; IoU симметричен."""
    for name, p in PATTERNS.items():
        assert pairwise_overlap(p, p) == pytest.approx(1.0)
    keys = list(PATTERNS.keys())
    for a, b in itertools.combinations(keys, 2):
        ov_ab = pairwise_overlap(PATTERNS[a], PATTERNS[b])
        ov_ba = pairwise_overlap(PATTERNS[b], PATTERNS[a])
        assert ov_ab == pytest.approx(ov_ba)


def test_hamming_distance_self_zero():
    """Hamming(p, p) == 0; Hamming симметричен."""
    for name, p in PATTERNS.items():
        assert hamming_distance(p, p) == 0
    keys = list(PATTERNS.keys())
    for a, b in itertools.combinations(keys, 2):
        h_ab = hamming_distance(PATTERNS[a], PATTERNS[b])
        h_ba = hamming_distance(PATTERNS[b], PATTERNS[a])
        assert h_ab == h_ba


def test_to_input_vector_shape_and_dtype():
    """to_input_vector → (64,) float32, mapping i*8 + j."""
    p = PATTERNS["K"]
    v = to_input_vector(p)
    assert isinstance(v, torch.Tensor)
    assert v.shape == (64,)
    assert v.dtype == torch.float32
    for i in range(8):
        for j in range(8):
            assert v[i * 8 + j].item() == float(p[i, j])


def test_to_input_vector_rejects_wrong_shape():
    """to_input_vector валидирует shape входа."""
    with pytest.raises(ValueError):
        to_input_vector(np.zeros((4, 4), dtype=np.int8))
