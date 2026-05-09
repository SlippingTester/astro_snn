"""Тесты для ``monitoring.ring_buffer.RingBuffer``."""

import tracemalloc

import torch

from monitoring.ring_buffer import RingBuffer


def test_ring_buffer_partial_fill():
    """3 push'а в буфер capacity=10 → get_ordered() даёт 3 элемента."""
    rb = RingBuffer(capacity=10, item_shape=(), dtype=torch.float32)
    for v in [1.0, 2.0, 3.0]:
        rb.push(torch.tensor(v))

    assert not rb.is_full()
    out = rb.get_ordered()
    assert out.shape == (3,)
    assert torch.equal(out, torch.tensor([1.0, 2.0, 3.0]))


def test_ring_buffer_full_fill():
    """capacity push'ей → is_full=True, порядок сохранён."""
    rb = RingBuffer(capacity=10, item_shape=(), dtype=torch.float32)
    for i in range(10):
        rb.push(torch.tensor(float(i)))

    assert rb.is_full()
    out = rb.get_ordered()
    assert out.shape == (10,)
    assert torch.equal(out, torch.arange(10, dtype=torch.float32))


def test_ring_buffer_overflow():
    """25 push'ей в capacity=10 → последние 10, в правильном порядке."""
    rb = RingBuffer(capacity=10, item_shape=(), dtype=torch.float32)
    for i in range(25):
        rb.push(torch.tensor(float(i)))

    assert rb.is_full()
    out = rb.get_ordered()
    assert out.shape == (10,)
    assert torch.equal(out, torch.arange(15, 25, dtype=torch.float32))


def test_ring_buffer_vector_items():
    """Поддержка тензоров формы (n,) корректна."""
    rb = RingBuffer(capacity=4, item_shape=(3,), dtype=torch.float32)
    for i in range(4):
        rb.push(torch.tensor([float(i), float(i + 1), float(i + 2)]))

    out = rb.get_ordered()
    assert out.shape == (4, 3)
    assert torch.equal(out[0], torch.tensor([0.0, 1.0, 2.0]))
    assert torch.equal(out[3], torch.tensor([3.0, 4.0, 5.0]))


def test_ring_buffer_overflow_vector():
    """Циклическая логика для тензоров формы (n,)."""
    rb = RingBuffer(capacity=3, item_shape=(2,), dtype=torch.float32)
    for i in range(7):
        rb.push(torch.tensor([float(i), float(i)]))

    out = rb.get_ordered()
    assert out.shape == (3, 2)
    # Должны остаться последние 3 значения: 4, 5, 6
    expected = torch.tensor([[4.0, 4.0], [5.0, 5.0], [6.0, 6.0]])
    assert torch.equal(out, expected)


def test_ring_buffer_reset():
    """reset() очищает буфер, get_ordered() возвращает пустой тензор."""
    rb = RingBuffer(capacity=5, item_shape=(2,), dtype=torch.float32)
    for i in range(7):
        rb.push(torch.tensor([float(i), float(i)]))

    rb.reset()
    assert not rb.is_full()
    out = rb.get_ordered()
    assert out.shape == (0, 2)


def test_ring_buffer_no_alloc_in_push():
    """100 push'ей после прогрева не аллоцируют > 1 KB совокупно.

    Прагматичный тест: ловит регрессию (если кто-то вставит torch.zeros
    в push), не доказывает теоретический zero-alloc.
    """
    rb = RingBuffer(capacity=100, item_shape=(64,), dtype=torch.float32)
    x = torch.randn(64)

    # Прогрев: первые вызовы могут аллоцировать кеш, и т. п.
    for _ in range(20):
        rb.push(x)

    tracemalloc.start()
    snap1 = tracemalloc.take_snapshot()
    for _ in range(100):
        rb.push(x)
    snap2 = tracemalloc.take_snapshot()
    tracemalloc.stop()

    diff = sum(s.size_diff for s in snap2.compare_to(snap1, "lineno"))
    assert diff < 1024, f"push() allocated {diff} bytes over 100 calls"


def test_ring_buffer_invalid_capacity():
    """capacity < 1 — ValueError."""
    import pytest

    with pytest.raises(ValueError):
        RingBuffer(capacity=0, item_shape=())
    with pytest.raises(ValueError):
        RingBuffer(capacity=-1, item_shape=())
