"""Unit-тесты для ACMSNNNetwork.set_gamma() (Этап 8 part B импл-1).

Свойства, которые гарантирует метод:
1. set_gamma(v) изменяет атрибут net.astrocytes.gamma на v.
2. set_gamma(0.0) на канонической сети (γ=2 в baseline) приводит к
   тому же поведению, что и явная инициализация с γ=0 в конфиге
   (через _override gamma) — separability/firing-метрики не сдвигаются
   относительно «явной γ=0» сборки.
3. set_gamma(2.0) активно модулирует w_eff: w_eff/w_base ≈ 1 + γ × a_astro.
4. Метод не вызывается в default-pathway → регрессия должна остаться
   бит-в-бит (smoke).
"""
from __future__ import annotations

import copy

import pytest
import torch

from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


def _make_baseline_net(gamma_override: float | None = None) -> ACMSNNNetwork:
    cfg = load_config("configs/baseline.yaml")
    if gamma_override is not None:
        cfg = copy.deepcopy(cfg)
        cfg["astrocytes"]["gamma"] = gamma_override
    torch.manual_seed(42)
    return ACMSNNNetwork(config=cfg)


def test_set_gamma_changes_attribute():
    """set_gamma(v) меняет net.astrocytes.gamma на v."""
    net = _make_baseline_net()
    assert float(net.astrocytes.gamma) == 2.0  # baseline.yaml default

    net.set_gamma(0.0)
    assert float(net.astrocytes.gamma) == 0.0

    net.set_gamma(3.5)
    assert float(net.astrocytes.gamma) == 3.5

    net.set_gamma(2.0)
    assert float(net.astrocytes.gamma) == 2.0


def test_set_gamma_zero_matches_explicit_gamma_zero():
    """set_gamma(0.0) даёт то же поведение step(), что и явная инициализация
    с γ=0. Сравниваем exc_spikes и v на коротком прогоне.
    """
    cfg = load_config("configs/baseline.yaml")
    n_input = cfg["architecture"]["n_input"]
    n_steps = 200

    # Сеть А: γ=2 init → set_gamma(0).
    torch.manual_seed(42)
    net_a = ACMSNNNetwork(config=cfg)
    net_a.set_gamma(0.0)

    # Сеть Б: γ=0 init напрямую через override.
    cfg_b = copy.deepcopy(cfg)
    cfg_b["astrocytes"]["gamma"] = 0.0
    torch.manual_seed(42)
    net_b = ACMSNNNetwork(config=cfg_b)

    # Один и тот же входной поток (детерм seed для torch.rand).
    torch.manual_seed(99)
    spikes_in = (torch.rand(n_steps, n_input) < 0.05).float()

    spikes_a = []
    spikes_b = []
    for t in range(n_steps):
        ra = net_a.step(spikes_in[t], learn=False)
        rb = net_b.step(spikes_in[t], learn=False)
        spikes_a.append(ra["exc_spikes"].clone())
        spikes_b.append(rb["exc_spikes"].clone())

    sa = torch.stack(spikes_a)
    sb = torch.stack(spikes_b)
    assert torch.equal(sa, sb), (
        f"set_gamma(0) vs init γ=0 differ: "
        f"max diff={(sa - sb).abs().max().item()}"
    )


def test_set_gamma_two_modulates_w_eff():
    """Алгебраическая проверка: при a_astro > 0 set_gamma(2) даёт
    w_eff/w_base ≈ 1 + 2 × a_astro, а set_gamma(0) даёт w_eff = w_base.

    Используем форсированную инъекцию Ca²⁺ выше порога — иначе
    динамика Ca²⁺ потребовала бы секунд симуляции (см. A2.7 phase 1 v2).
    Этот тест проверяет ТОЛЬКО арифметику модуляции через set_gamma,
    не динамику.
    """
    net = _make_baseline_net()
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    # Форсируем Ca²⁺ выше порога 0.3.
    net.astrocytes.ca.fill_(0.5)
    # Один step с произвольным входом, чтобы forward пересчитал a_astro
    # и compute_modulation/update_effective_weights отработали.
    spk = torch.zeros(net.n_input)

    # === γ=2 ===
    net.set_gamma(2.0)
    # Несколько шагов чтобы mGluR-кинетика подтянулась.
    for _ in range(5000):  # 500 мс — больше τ_rise=500 мс
        net.astrocytes.ca.fill_(0.5)  # удержать Ca выше порога
        net.step(spk, learn=False)
    w_eff_mean_g2 = float(net.syn_exc_exc.w_eff.mean())
    w_base_mean_g2 = float(net.syn_exc_exc.w_base.mean())
    a_astro_mean_g2 = float(net.astrocytes.a_astro.mean())

    # === γ=0, та же сеть, тот же Ca²⁺-режим ===
    net.set_gamma(0.0)
    net.astrocytes.ca.fill_(0.5)
    net.step(spk, learn=False)
    w_eff_mean_g0 = float(net.syn_exc_exc.w_eff.mean())
    w_base_mean_g0 = float(net.syn_exc_exc.w_base.mean())

    assert a_astro_mean_g2 > 0.05, (
        f"a_astro={a_astro_mean_g2} — Ca²⁺-инъекция не активировала "
        f"астроциты (mGluR не срабатывает?)"
    )
    # γ=2 → w_eff > w_base
    assert w_eff_mean_g2 > w_base_mean_g2, (
        f"γ=2: w_eff={w_eff_mean_g2} не больше w_base={w_base_mean_g2}"
    )
    # γ=0 → w_eff = w_base
    assert abs(w_eff_mean_g0 - w_base_mean_g0) < 1e-6, (
        f"γ=0: w_eff={w_eff_mean_g0} != w_base={w_base_mean_g0}"
    )
    # Точная арифметика: ratio ≈ 1 + γ × a_astro_mean
    expected_ratio = 1.0 + 2.0 * a_astro_mean_g2
    actual_ratio = w_eff_mean_g2 / w_base_mean_g2
    # Допуск 5% — t.к. a_astro распределено не равномерно по доменам
    # и mean(w_eff) != mean(w_base) × (1 + γ × mean(a_astro)) точно.
    assert abs(actual_ratio - expected_ratio) / expected_ratio < 0.05, (
        f"w_eff/w_base ratio={actual_ratio:.4f} != "
        f"1 + 2 × a_astro={expected_ratio:.4f}"
    )


def test_set_gamma_idempotent():
    """Двойной вызов set_gamma(v) даёт то же значение."""
    net = _make_baseline_net()
    net.set_gamma(1.5)
    net.set_gamma(1.5)
    assert float(net.astrocytes.gamma) == 1.5
