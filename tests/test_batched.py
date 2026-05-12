"""Этап 7 / B7 — batch-функциональные тесты.

Восемь тестов из A3.3, проверяющих корректность batched-API и сохранение
бит-в-бит на канонических метриках:

1. ``test_batched_lif_identity_at_B1``
2. ``test_batched_lif_independence``
3. ``test_batched_stdp_einsum_vs_outer``
4. ``test_batched_gap_junction_independence``
5. ``test_batched_astrocyte_reset``
6. ``test_batched_canonical_smoke`` — главный тест: batch[0] на B=4 должен
   сойтись с одиночным 1D-прогоном при идентичных входах.
7. ``test_batched_seed_reproducibility``
8. ``test_batched_modulation_per_element``
"""

from __future__ import annotations

import torch

from neurons.lif import LIFNeuronLayer
from synapses.synapse import SynapseLayer
from astrocytes.astrocyte import AstrocyteLayer
from learning.stdp import STDPLearner
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


# Допуск для сравнения batched-пути с legacy. Различия возникают из-за
# порядка операций с плавающей точкой / выбора BLAS-пути (например,
# ``ca @ adj.T`` против ``adj @ ca``). На коротких прогонах (100 мс)
# относительная погрешность не превышает 1e-5.
_ATOL = 1e-5
_RTOL = 1e-5


# -----------------------------------------------------------------------------
# 1. LIF identity at B=1
# -----------------------------------------------------------------------------

def test_batched_lif_identity_at_B1():
    """LIF на batched (1, n) входе должен дать тот же spikes, что и 1D (n,).

    Допуск ``_ATOL`` — поэлементные ops детерминированы, ожидаемо бит-в-бит,
    но оставляем допуск на случай разнобоя BLAS-путей.
    """
    n = 32
    torch.manual_seed(0)
    i_syn = torch.randn(n) * 50.0 + 20.0

    lif_1d = LIFNeuronLayer(n_neurons=n, dt=0.1)
    lif_2d = LIFNeuronLayer(n_neurons=n, dt=0.1)

    # 50 шагов одинакового тока, чтобы накопить достаточный pattern спайков.
    for _ in range(50):
        s_1d = lif_1d.forward(i_syn)
        s_2d = lif_2d.forward(i_syn.unsqueeze(0))

    assert s_1d.shape == (n,)
    assert s_2d.shape == (1, n)
    assert torch.allclose(s_1d, s_2d.squeeze(0), atol=_ATOL, rtol=_RTOL)
    assert torch.allclose(
        lif_1d.v, lif_2d.v.squeeze(0), atol=_ATOL, rtol=_RTOL)


# -----------------------------------------------------------------------------
# 2. LIF independence between batch elements
# -----------------------------------------------------------------------------

def test_batched_lif_independence():
    """Разные i_syn[0] и i_syn[1] должны давать разные v и spikes."""
    n = 16
    lif = LIFNeuronLayer(n_neurons=n, dt=0.1)
    # i_syn[0] подаёт сильный ток (вызовет спайк), i_syn[1] — нулевой.
    i_syn = torch.zeros(2, n)
    i_syn[0] = 50.0

    spikes_seen = torch.zeros(2)
    for _ in range(100):
        s = lif.forward(i_syn)
        spikes_seen += s.sum(dim=1)

    # v разделились: первый элемент батча должен быть выше потенциала покоя.
    assert lif.v.shape == (2, n)
    assert not torch.allclose(lif.v[0], lif.v[1], atol=1e-3)
    # Первый элемент должен спайкать, второй — нет.
    assert spikes_seen[0].item() > 0
    assert spikes_seen[1].item() == 0


# -----------------------------------------------------------------------------
# 3. STDP einsum (batched) vs outer (1D)
# -----------------------------------------------------------------------------

def test_batched_stdp_einsum_vs_outer():
    """Для B=1 batched einsum даёт тот же dw, что legacy outer.

    Сравнение через идентичные входы (один и тот же random pre/post),
    единственный forward — trace ещё нулевой.
    """
    n_pre, n_post = 8, 16
    torch.manual_seed(1)
    pre = (torch.rand(n_pre) < 0.5).float()
    post = (torch.rand(n_post) < 0.5).float()
    w = torch.rand(n_pre, n_post)
    mask = (torch.rand(n_pre, n_post) < 0.5).float()

    stdp_1d = STDPLearner(n_pre=n_pre, n_post=n_post)
    stdp_2d = STDPLearner(n_pre=n_pre, n_post=n_post)

    dw_1d = stdp_1d.forward(pre, post, w, mask)
    dw_2d = stdp_2d.forward(pre.unsqueeze(0), post.unsqueeze(0), w, mask)

    # Возврат — shared shape (n_pre, n_post) для обеих веток.
    assert dw_1d.shape == (n_pre, n_post)
    assert dw_2d.shape == (n_pre, n_post)
    assert torch.allclose(dw_1d, dw_2d, atol=_ATOL, rtol=_RTOL)

    # Дополнительная проверка: B>1 с одинаковыми входами всё равно даёт dw_1d.
    stdp_b3 = STDPLearner(n_pre=n_pre, n_post=n_post)
    pre_b = pre.unsqueeze(0).expand(3, -1).contiguous()
    post_b = post.unsqueeze(0).expand(3, -1).contiguous()
    dw_b3 = stdp_b3.forward(pre_b, post_b, w, mask)
    assert dw_b3.shape == (n_pre, n_post)
    assert torch.allclose(dw_b3, dw_1d, atol=_ATOL, rtol=_RTOL)


# -----------------------------------------------------------------------------
# 4. Astrocyte gap_junction independence
# -----------------------------------------------------------------------------

def test_batched_gap_junction_independence():
    """Разные ca[0] и ca[1] дают разные J_gap.

    Используем static gap (dynamic_gap=False) и устанавливаем ca напрямую
    через перевыделение буфера, минуя forward.
    """
    n_exc = 64
    astro = AstrocyteLayer(
        n_excitatory=n_exc, domain_size=4, dynamic_gap=False, g_gap=0.1)
    astro.set_batch_size(2)

    # Создаём явно разную ca для batch[0] и batch[1].
    astro.ca[0].fill_(0.05)  # batch[0]: равномерный базал.
    astro.ca[1, 0] = 0.5     # batch[1]: один астроцит с высоким Ca.
    astro.ca[1, 1:] = 0.05

    j_gap = astro._gap_junction_current()
    assert j_gap.shape == (2, astro.n_astrocytes)
    # Для batch[0] (равномерный ca) ток через gap junctions нулевой.
    assert torch.allclose(j_gap[0], torch.zeros(astro.n_astrocytes),
                           atol=1e-8)
    # Для batch[1] (градиент Ca) ток ненулевой.
    assert j_gap[1].abs().sum().item() > 0


# -----------------------------------------------------------------------------
# 5. Astrocyte reset zeroes all batch copies
# -----------------------------------------------------------------------------

def test_batched_astrocyte_reset():
    """reset_state() обнуляет все B копий ca / a_astro / x_rise.

    Установим состояние напрямую (быстрее и надёжнее, чем гнать forward
    до Ca²⁺-порога) и проверим, что reset обнулил все batch-элементы.
    """
    n_exc = 64
    astro = AstrocyteLayer(
        n_excitatory=n_exc, domain_size=4, use_mgluR=True)
    astro.set_batch_size(3)

    # Накачаем разное состояние в каждый batch-элемент напрямую.
    astro.ca.fill_(0.5)
    astro.a_astro.fill_(0.8)
    astro.x_rise.fill_(0.1)

    astro.reset_state()

    assert astro.ca.shape == (3, astro.n_astrocytes)
    assert torch.allclose(
        astro.ca, torch.full_like(astro.ca, astro.ca_base))
    assert torch.allclose(astro.a_astro, torch.zeros_like(astro.a_astro))
    assert torch.allclose(astro.x_rise, torch.zeros_like(astro.x_rise))


# -----------------------------------------------------------------------------
# 6. Canonical batched smoke: batch[0] ≈ 1D run on identical inputs
# -----------------------------------------------------------------------------

def _make_net() -> ACMSNNNetwork:
    cfg = load_config()
    return ACMSNNNetwork(cfg)


def test_batched_canonical_smoke():
    """Короткий canonical 100 мс на B=4: batch[0] совпадает с не-batched.

    Самый важный тест B7 — гарантирует, что batched-путь не разъезжается с
    legacy при идентичных входах. Допуск ``_ATOL`` — за 1000 шагов
    относительная погрешность не превышает 1e-5 (см. A4.2).
    """
    n_steps = 1000  # 100 мс при dt=0.1 мс

    # 1. Legacy 1D прогон.
    torch.manual_seed(42)
    net_1d = _make_net()
    net_1d.reset()
    torch.manual_seed(42)
    # Poisson 50 Hz: при dt=0.1 мс P(spike) = 50*0.1e-3 = 0.005.
    inputs_1d = (
        torch.rand(n_steps, net_1d.n_input) < 0.005).float()

    history_v_1d = []
    history_ca_1d = []
    for t in range(n_steps):
        result = net_1d.step(inputs_1d[t], learn=True)
        if t == n_steps - 1:
            history_v_1d.append(result["exc_v"].clone())
            history_ca_1d.append(result["ca"].clone())

    # 2. Batched B=4 прогон с идентичными входами для всех b.
    torch.manual_seed(42)
    net_b = _make_net()
    net_b.set_batch_size(4)
    net_b.reset()
    # Тот же seed → тот же inputs_1d. Реплицируем по batch.
    torch.manual_seed(42)
    inputs_b = (
        torch.rand(n_steps, net_b.n_input) < 0.005).float()
    inputs_b = inputs_b.unsqueeze(1).expand(-1, 4, -1).contiguous()

    history_v_b = []
    history_ca_b = []
    for t in range(n_steps):
        result = net_b.step(inputs_b[t], learn=True)
        if t == n_steps - 1:
            history_v_b.append(result["exc_v"].clone())
            history_ca_b.append(result["ca"].clone())

    # batch[0] финальный v должен совпасть с 1D финальным v.
    assert history_v_b[0].shape == (4, net_b.n_exc)
    assert history_v_1d[0].shape == (net_1d.n_exc,)
    assert torch.allclose(
        history_v_b[0][0], history_v_1d[0], atol=_ATOL, rtol=_RTOL), (
        f"v drift: max abs = "
        f"{(history_v_b[0][0] - history_v_1d[0]).abs().max().item():.2e}")
    assert torch.allclose(
        history_ca_b[0][0], history_ca_1d[0], atol=_ATOL, rtol=_RTOL)


# -----------------------------------------------------------------------------
# 7. Seed reproducibility for batched runs
# -----------------------------------------------------------------------------

def test_batched_seed_reproducibility():
    """Два независимых batched прогона с одинаковым seed дают одинаковый
    финальный exc_v."""
    n_steps = 200

    def _run() -> torch.Tensor:
        torch.manual_seed(42)
        net = _make_net()
        net.set_batch_size(2)
        net.reset()
        torch.manual_seed(42)
        inputs = (torch.rand(n_steps, net.n_input) < 0.005).float()
        inputs_b = inputs.unsqueeze(1).expand(-1, 2, -1).contiguous()
        for t in range(n_steps):
            result = net.step(inputs_b[t], learn=True)
        return result["exc_v"].clone()

    v1 = _run()
    v2 = _run()
    assert torch.allclose(v1, v2, atol=0.0, rtol=0.0), (
        "batched run is not deterministic under fixed seed")


# -----------------------------------------------------------------------------
# 8. Modulation per batch element (E→E w_eff differs)
# -----------------------------------------------------------------------------

def test_batched_modulation_per_element():
    """w_eff E→E синапса в batched режиме различается между batch-элементами.

    Принудительно расходим ca в двух batch-элементах через прямую установку
    (быстрее, чем гнать canonical прогон до Ca²⁺ ≥ ca_threshold=0.3). Один
    forward пересчитает a_astro, compute_modulation вернёт (B, n_exc) с
    разными значениями для b=0 и b=1, и update_effective_weights запишет
    разные w_eff[0] / w_eff[1].
    """
    torch.manual_seed(7)
    net = _make_net()
    net.set_batch_size(2)
    net.reset()

    # ca[0] > ca_threshold → a_astro[0] = 1.0 → modulation = 1 + γ·1 = 3.0
    # ca[1] < ca_threshold → a_astro[1] = 0   → modulation = 1.0
    net.astrocytes.ca[0].fill_(0.5)
    net.astrocytes.ca[1].fill_(0.1)

    # Один step без input — модуляция обновит w_eff по текущему ca.
    inputs = torch.zeros(2, net.n_input)
    net.step(inputs, learn=False)

    w_eff = net.syn_exc_exc.w_eff
    assert w_eff.shape == (2, net.n_exc, net.n_exc)
    diff = (w_eff[0] - w_eff[1]).abs().mean().item()
    assert diff > 1e-4, (
        f"per-batch modulation expected to differ, but mean |diff| = {diff:.2e}")
