"""Тесты для ``monitoring.metrics.l2_distance``."""

import pytest
import torch

from monitoring.metrics.l2_distance import l2_state_distance


def _make_snapshot(seed: int) -> dict:
    torch.manual_seed(seed)
    return {
        "w_base": torch.randn(32, 32),
        "w_eff": torch.randn(32, 32),
        "ca": torch.rand(8),
        "voltage_mean": torch.randn(32) * 5 - 65,
    }


def test_l2_identical_zero():
    """Идентичные снимки → нулевые расстояния по всем компонентам."""
    snap = _make_snapshot(0)
    out = l2_state_distance(snap, snap)
    for c, d in out.items():
        assert d == 0.0, f"{c}: expected 0, got {d}"


def test_l2_constant_shift():
    """Сдвиг всех значений на 1.0 → нормализованное расстояние 1.0."""
    a = {
        "w_base": torch.zeros(32, 32),
        "w_eff": torch.zeros(32, 32),
        "ca": torch.zeros(8),
        "voltage_mean": torch.zeros(32),
    }
    b = {k: v + 1.0 for k, v in a.items()}
    out = l2_state_distance(a, b)
    for c, d in out.items():
        assert abs(d - 1.0) < 1e-10, f"{c}: expected 1.0, got {d}"


def test_l2_components_filter():
    """Указанные компоненты возвращаются с правильными ключами."""
    snap_a = _make_snapshot(0)
    snap_b = _make_snapshot(1)

    out = l2_state_distance(snap_a, snap_b, components=["w_eff", "ca"])
    assert set(out.keys()) == {"w_eff", "ca"}


def test_l2_default_components():
    """При components=None используются дефолты."""
    snap_a = _make_snapshot(0)
    snap_b = _make_snapshot(1)
    out = l2_state_distance(snap_a, snap_b)
    assert set(out.keys()) == {"w_base", "w_eff", "ca", "voltage_mean"}


def test_l2_shape_mismatch_raises():
    """Несовпадение размерностей → ValueError."""
    a = {"w_base": torch.zeros(32, 32)}
    b = {"w_base": torch.zeros(16, 16)}
    with pytest.raises(ValueError):
        l2_state_distance(a, b, components=["w_base"])


def test_l2_normalization_size_independence():
    """Норма-на-sqrt(numel) даёт одинаковую дистанцию для тензоров разного размера
    при том же характерном масштабе разности."""
    a_small = {"x": torch.zeros(16)}
    b_small = {"x": torch.full((16,), 0.5)}
    a_big = {"x": torch.zeros(1024)}
    b_big = {"x": torch.full((1024,), 0.5)}
    d_small = l2_state_distance(a_small, b_small, components=["x"])["x"]
    d_big = l2_state_distance(a_big, b_big, components=["x"])["x"]
    assert abs(d_small - d_big) < 1e-10
    assert abs(d_small - 0.5) < 1e-10
