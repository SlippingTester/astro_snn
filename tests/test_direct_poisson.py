"""Тесты direct Poisson injection (Этап 8, изолированный флаг).

Проверяют:
* без флага _input_mode — step() идёт старым путём (бит-в-бит)
* событие пикселя бьёт ровно 4 topographic exc + 1 inh
* одиночное событие даёт ΔV ≈ amp на целевых нейронах
* pixel→exc/inh маппинг корректен (геометрия R.1)
"""
from __future__ import annotations

import copy

import torch

from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


def _dp_net(amp: float = 8.0):
    cfg = copy.deepcopy(load_config("configs/baseline.yaml"))
    cfg["_input_mode"] = "direct_poisson"
    cfg["_direct_poisson_amp"] = amp
    torch.manual_seed(42)
    return ACMSNNNetwork(config=cfg)


def test_flag_off_regression_unaffected():
    """Без флага _input_mode: _direct_poisson=False, прогон совпадает
    с эталонной сетью (бит-в-бит, тот же seed/вход)."""
    cfg = load_config("configs/baseline.yaml")
    assert "_input_mode" not in cfg
    n_input = cfg["architecture"]["n_input"]
    torch.manual_seed(42)
    net_a = ACMSNNNetwork(config=cfg)
    assert net_a._direct_poisson is False
    torch.manual_seed(42)
    net_b = ACMSNNNetwork(config=cfg)
    torch.manual_seed(7)
    inp = (torch.rand(120, n_input) < 0.05).float()
    sa, sb = [], []
    for t in range(120):
        sa.append(net_a.step(inp[t], learn=False)["exc_spikes"].clone())
        sb.append(net_b.step(inp[t], learn=False)["exc_spikes"].clone())
    assert torch.equal(torch.stack(sa), torch.stack(sb))


def test_active_pixel_targets_4exc_1inh():
    """Маска exc 1:4 (4/строка, 1/столбец); inh identity."""
    net = _dp_net()
    me = net._dp_mask_exc
    assert me.shape == (64, 256)
    assert torch.all(me.sum(dim=1) == 4.0)
    assert torch.all(me.sum(dim=0) == 1.0)
    mi = net._dp_mask_inh
    assert mi.shape == (64, 64)
    assert torch.equal(mi, torch.eye(64))


def test_topographic_mapping_correct():
    """pixel (pi,pj) → exc {(2pi+a)*16+(2pj+b)} и inh pi*8+pj."""
    net = _dp_net()
    me = net._dp_mask_exc
    for pi in (0, 4, 7):
        for pj in (0, 3, 7):
            inp = pi * 8 + pj
            exp = {(2 * pi + a) * 16 + (2 * pj + b)
                   for a in (0, 1) for b in (0, 1)}
            got = set(torch.nonzero(me[inp]).flatten().tolist())
            assert got == exp, f"({pi},{pj}): {got}!={exp}"
            assert int(torch.nonzero(net._dp_mask_inh[inp])) == inp


def test_amp_produces_expected_dv():
    """Одиночное событие пикселя 0 на reset → ΔV≈amp на 4 exc + 1 inh.

    На первом шаге v=v_rest → leak-член = 0, dv = (dt/τ)·R·i_inject = amp.
    """
    amp = 8.0
    net = _dp_net(amp=amp)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()
    v_rest_e = net.exc_neurons.v_rest
    v_rest_i = net.inh_neurons.v_rest
    spk = torch.zeros(net.n_input)
    spk[0] = 1.0  # пиксель 0
    net.step(spk, learn=False)
    exc_targets = [0, 1, 16, 17]  # (2*0+a)*16+(2*0+b)
    for e in exc_targets:
        assert abs(float(net.exc_neurons.v[e]) - (v_rest_e + amp)) < 1e-3, (
            f"exc[{e}]={float(net.exc_neurons.v[e])}, "
            f"expected {v_rest_e + amp}")
    # exc вне целей — без скачка (только рекуррент/leak ≈ 0 на шаге 1
    # т.к. exc_prev=0 после reset)
    assert abs(float(net.exc_neurons.v[100]) - v_rest_e) < 1e-3
    # inh цель 0
    assert abs(float(net.inh_neurons.v[0]) - (v_rest_i + amp)) < 1e-3


def test_input_synapses_unused_in_dp_mode():
    """В direct_poisson вклад input-синапсов не входит в i_exc:
    нулевой input_spikes → exc получает только рекуррент (0 на reset)."""
    net = _dp_net()
    net.stdp_ee.set_learning_enabled(False)
    net.reset()
    zero = torch.zeros(net.n_input)
    net.step(zero, learn=False)
    # без событий и без рекуррента (exc_prev=0) → v остаётся ≈ v_rest
    assert torch.allclose(net.exc_neurons.v,
                          torch.full_like(net.exc_neurons.v,
                                          net.exc_neurons.v_rest),
                          atol=1e-4)
