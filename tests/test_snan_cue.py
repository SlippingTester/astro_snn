"""Тесты для experiments/snan/cue.py — salt-and-pepper noise."""
from __future__ import annotations

import numpy as np
import pytest

from experiments.snan.cue import apply_salt_and_pepper
from experiments.snan.patterns import PATTERNS


def test_noise_zero_preserves_pattern():
    """noise_level=0.0 → паттерн не меняется."""
    rng = np.random.default_rng(42)
    for name, p in PATTERNS.items():
        result = apply_salt_and_pepper(p, 0.0, rng)
        np.testing.assert_array_equal(result, p)


def test_noise_one_full_inversion():
    """noise_level=1.0 → паттерн инвертирован целиком (все 64 пикселя)."""
    rng = np.random.default_rng(42)
    for name, p in PATTERNS.items():
        result = apply_salt_and_pepper(p, 1.0, rng)
        np.testing.assert_array_equal(result, 1 - p)


def test_noise_partial_correct_count():
    """noise_level=0.25 → ровно round(0.25*64) = 16 пикселей различаются."""
    rng = np.random.default_rng(42)
    p = PATTERNS["K"]
    result = apply_salt_and_pepper(p, 0.25, rng)
    n_diff = int(np.logical_xor(p.astype(bool), result.astype(bool)).sum())
    assert n_diff == 16


def test_noise_does_not_mutate_input():
    """apply_salt_and_pepper не меняет переданный pattern."""
    rng = np.random.default_rng(42)
    p = PATTERNS["X"].copy()
    p_before = p.copy()
    _ = apply_salt_and_pepper(p, 0.5, rng)
    np.testing.assert_array_equal(p, p_before)


def test_noise_reproducible_with_same_seed():
    """Один seed → одинаковый результат."""
    p = PATTERNS["0"]
    r1 = apply_salt_and_pepper(p, 0.3, np.random.default_rng(123))
    r2 = apply_salt_and_pepper(p, 0.3, np.random.default_rng(123))
    np.testing.assert_array_equal(r1, r2)


def test_noise_level_out_of_range_raises():
    """noise_level вне [0, 1] → ValueError."""
    p = PATTERNS["K"]
    rng = np.random.default_rng(42)
    with pytest.raises(ValueError):
        apply_salt_and_pepper(p, -0.1, rng)
    with pytest.raises(ValueError):
        apply_salt_and_pepper(p, 1.1, rng)
