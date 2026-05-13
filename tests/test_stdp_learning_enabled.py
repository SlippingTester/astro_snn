"""Unit-тесты для STDPLearner.learning_enabled (Этап 8 CP1).

Свойства, которые гарантирует флаг:
1. Default learning_enabled=True → бит-в-бит со старым поведением
   (regression-тест отдельно: pytest -m regression).
2. При learning_enabled=False:
   а) forward(...) возвращает нулевой dw shape (n_pre, n_post),
   б) трассы (trace_pre / trace_post) всё равно обновляются,
   в) переключение туда-обратно не вызывает скачков.
"""
from __future__ import annotations

import torch

from learning.stdp import STDPLearner


def _make_stdp(n_pre: int = 8, n_post: int = 6, seed: int = 0) -> STDPLearner:
    torch.manual_seed(seed)
    return STDPLearner(
        n_pre=n_pre, n_post=n_post,
        a_plus=0.01, a_minus=0.012,
        tau_plus=20.0, tau_minus=20.0,
        learning_rate=0.01, dt=0.1,
    )


def _random_spikes(n: int, p: float = 0.2, seed: int = 0) -> torch.Tensor:
    torch.manual_seed(seed)
    return (torch.rand(n) < p).float()


def test_default_learning_enabled_true():
    """По умолчанию обучение включено."""
    stdp = _make_stdp()
    assert stdp.learning_enabled is True


def test_disabled_returns_zero_dw():
    """При learning_enabled=False forward возвращает (n_pre, n_post) zeros."""
    stdp = _make_stdp()
    stdp.set_learning_enabled(False)
    pre = _random_spikes(stdp.n_pre, p=0.5, seed=1)
    post = _random_spikes(stdp.n_post, p=0.5, seed=2)
    mask = torch.ones(stdp.n_pre, stdp.n_post)
    w = torch.zeros(stdp.n_pre, stdp.n_post)
    dw = stdp.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)
    assert dw.shape == (stdp.n_pre, stdp.n_post)
    assert torch.all(dw == 0.0)


def test_disabled_still_updates_traces():
    """Трассы продолжают обновляться даже при learning_enabled=False."""
    stdp = _make_stdp()
    stdp.set_learning_enabled(False)
    pre = torch.ones(stdp.n_pre)
    post = torch.ones(stdp.n_post)
    mask = torch.ones(stdp.n_pre, stdp.n_post)
    w = torch.zeros(stdp.n_pre, stdp.n_post)

    assert torch.all(stdp.trace_pre == 0.0)
    assert torch.all(stdp.trace_post == 0.0)
    stdp.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)
    # trace = 0 * decay + 1 = 1 (для каждого спайкнувшего нейрона)
    assert torch.all(stdp.trace_pre > 0.0)
    assert torch.all(stdp.trace_post > 0.0)


def test_toggle_round_trip_traces_equivalent():
    """Переключение enabled=True → False → True эквивалентно постоянному
    enabled=True по состоянию трасс (флаг влияет только на dw, не на трассы).
    """
    pre = _random_spikes(8, p=0.4, seed=10)
    post = _random_spikes(6, p=0.4, seed=11)
    mask = torch.ones(8, 6)
    w = torch.zeros(8, 6)

    # Reference run, всё время enabled=True.
    ref = _make_stdp()
    for _ in range(20):
        ref.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)
    ref_trace_pre = ref.trace_pre.clone()
    ref_trace_post = ref.trace_post.clone()

    # Run с переключением: 5 шагов on, 5 off, 5 on, 5 off.
    toggled = _make_stdp()
    for i in range(20):
        toggled.set_learning_enabled((i // 5) % 2 == 0)
        toggled.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)

    torch.testing.assert_close(toggled.trace_pre, ref_trace_pre)
    torch.testing.assert_close(toggled.trace_post, ref_trace_post)


def test_enabled_default_bit_exact_dw():
    """Бит-в-бит: forward с явным learning_enabled=True (default) даёт
    тот же dw, что и явный set_learning_enabled(True) после False→True.
    """
    pre = _random_spikes(8, p=0.4, seed=20)
    post = _random_spikes(6, p=0.4, seed=21)
    mask = torch.ones(8, 6)
    w = torch.zeros(8, 6)

    a = _make_stdp()
    dw_a = a.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)

    b = _make_stdp()
    b.set_learning_enabled(False)
    b.set_learning_enabled(True)
    dw_b = b.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)

    torch.testing.assert_close(dw_a, dw_b, atol=0.0, rtol=0.0)


def test_disabled_batched_returns_zero_dw():
    """Batched-режим: learning_enabled=False возвращает (n_pre, n_post) zeros."""
    stdp = _make_stdp()
    stdp.set_learning_enabled(False)
    B = 3
    pre = torch.rand(B, stdp.n_pre).round()
    post = torch.rand(B, stdp.n_post).round()
    mask = torch.ones(stdp.n_pre, stdp.n_post)
    w = torch.zeros(stdp.n_pre, stdp.n_post)
    dw = stdp.forward(pre_spikes=pre, post_spikes=post, w=w, mask=mask)
    assert dw.shape == (stdp.n_pre, stdp.n_post)
    assert torch.all(dw == 0.0)
    # Трассы расширились до batched и обновляются.
    assert stdp.trace_pre.shape == (B, stdp.n_pre)
    assert stdp.trace_post.shape == (B, stdp.n_post)
