"""Тесты для ``monitoring.welford.WelfordAccumulator``."""

import numpy as np
import torch

from monitoring.welford import WelfordAccumulator


def test_welford_matches_numpy_scalar():
    """1000 случайных скаляров: mean и std должны совпасть с numpy в 1e-10."""
    torch.manual_seed(0)
    xs = torch.randn(1000, dtype=torch.float64)

    acc = WelfordAccumulator(shape=(), dtype=torch.float64)
    for x in xs:
        acc.update(x)

    np_xs = xs.numpy()
    assert abs(acc.mean.item() - np.mean(np_xs)) < 1e-10
    assert abs(acc.std.item() - np.std(np_xs, ddof=1)) < 1e-10


def test_welford_matches_numpy_vector():
    """1000 случайных тензоров (256,): поэлементное совпадение с numpy."""
    torch.manual_seed(1)
    xs = torch.randn(1000, 256, dtype=torch.float64)

    acc = WelfordAccumulator(shape=(256,), dtype=torch.float64)
    for i in range(xs.shape[0]):
        acc.update(xs[i])

    np_xs = xs.numpy()
    np_mean = np_xs.mean(axis=0)
    np_std = np_xs.std(axis=0, ddof=1)

    assert torch.allclose(acc.mean, torch.from_numpy(np_mean), atol=1e-10)
    assert torch.allclose(acc.std, torch.from_numpy(np_std), atol=1e-10)


def test_welford_matrix_shape():
    """Накопитель формы (16, 16) корректно работает."""
    torch.manual_seed(2)
    xs = torch.randn(100, 16, 16, dtype=torch.float64)

    acc = WelfordAccumulator(shape=(16, 16), dtype=torch.float64)
    for i in range(xs.shape[0]):
        acc.update(xs[i])

    np_mean = xs.numpy().mean(axis=0)
    assert torch.allclose(acc.mean, torch.from_numpy(np_mean), atol=1e-10)
    assert acc.mean.shape == (16, 16)
    assert acc.std.shape == (16, 16)


def test_welford_serialization_roundtrip():
    """from_dict(to_dict()) восстанавливает накопитель бит-в-бит."""
    torch.manual_seed(3)
    acc = WelfordAccumulator(shape=(8,), dtype=torch.float64)
    for _ in range(50):
        acc.update(torch.randn(8, dtype=torch.float64))

    data = acc.to_dict()
    restored = WelfordAccumulator.from_dict(data)

    assert restored.n == acc.n
    assert torch.equal(restored.mean, acc.mean)
    assert torch.equal(restored.M2, acc.M2)
    assert torch.equal(restored.variance, acc.variance)


def test_welford_variance_when_n_lt_2():
    """variance — нулевой тензор при n=0 и n=1."""
    acc = WelfordAccumulator(shape=(4,))
    assert torch.equal(acc.variance, torch.zeros(4))
    assert acc.variance.shape == (4,)

    acc.update(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    assert torch.equal(acc.variance, torch.zeros(4))


def test_welford_reset():
    """reset() возвращает накопитель в исходное состояние."""
    acc = WelfordAccumulator(shape=(3,))
    for _ in range(20):
        acc.update(torch.randn(3))

    assert acc.n == 20
    acc.reset()

    assert acc.n == 0
    assert torch.equal(acc.mean, torch.zeros(3))
    assert torch.equal(acc.M2, torch.zeros(3))


def test_welford_update_batch_matches_sequential():
    """update_batch(x) даёт тот же результат, что серия update(x[i])."""
    torch.manual_seed(4)
    xs = torch.randn(50, 4, dtype=torch.float64)

    seq = WelfordAccumulator(shape=(4,), dtype=torch.float64)
    for i in range(xs.shape[0]):
        seq.update(xs[i])

    batched = WelfordAccumulator(shape=(4,), dtype=torch.float64)
    batched.update_batch(xs)

    assert seq.n == batched.n
    assert torch.allclose(seq.mean, batched.mean, atol=1e-12)
    assert torch.allclose(seq.M2, batched.M2, atol=1e-12)
