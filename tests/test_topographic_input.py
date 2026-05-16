"""Тесты топографического входа (Этап 8, изолированный флаг).

Проверяют:
* exc 1:4 — каждый input → ровно 4 exc, каждый exc → ровно 1 input
* inh 1:1 — identity 64×64
* domain balance — каждый астро-домен 16 exc + 4 inh
* регрессия не задета без флага (маски остаются random/full)
"""
from __future__ import annotations

import copy

import torch

from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


def _topo_net():
    cfg = copy.deepcopy(load_config("configs/baseline.yaml"))
    cfg["_input_topology"] = "topographic"
    torch.manual_seed(42)
    return ACMSNNNetwork(config=cfg)


def test_exc_mask_4_per_input():
    """Каждая строка mask input→exc имеет ровно 4 единицы."""
    net = _topo_net()
    m = net.syn_input_exc.mask
    assert m.shape == (64, 256)
    row_sums = m.sum(dim=1)
    assert torch.all(row_sums == 4.0), f"row sums: {row_sums.unique()}"


def test_exc_mask_1_per_exc():
    """Каждый столбец mask input→exc имеет ровно 1 единицу."""
    net = _topo_net()
    col_sums = net.syn_input_exc.mask.sum(dim=0)
    assert torch.all(col_sums == 1.0), f"col sums: {col_sums.unique()}"


def test_exc_mask_geometry():
    """Пиксель (pi,pj) → exc-блок (2pi+a, 2pj+b) в решётке 16×16."""
    net = _topo_net()
    m = net.syn_input_exc.mask
    for pi in (0, 3, 7):
        for pj in (0, 5, 7):
            inp = pi * 8 + pj
            expected = {(2 * pi + a) * 16 + (2 * pj + b)
                        for a in (0, 1) for b in (0, 1)}
            got = set(torch.nonzero(m[inp]).flatten().tolist())
            assert got == expected, f"({pi},{pj}): {got} != {expected}"


def test_inh_mask_identity():
    """mask input→inh — диагональная (identity 64×64)."""
    net = _topo_net()
    m = net.syn_input_inh.mask
    assert m.shape == (64, 64)
    assert torch.equal(m, torch.eye(64))


def test_weights_zeroed_outside_mask():
    """w_base/w_eff обнулены вне топографической маски."""
    net = _topo_net()
    me = net.syn_input_exc.mask
    assert torch.all(net.syn_input_exc.w_base[me == 0] == 0.0)
    assert torch.all(net.syn_input_exc.w_eff[me == 0] == 0.0)
    mi = net.syn_input_inh.mask
    assert torch.all(net.syn_input_inh.w_base[mi == 0] == 0.0)


def test_domain_balance():
    """Каждый астро-домен покрывает 16 exc; глобальный E/I 256:64=4:1."""
    net = _topo_net()
    dm = net.astrocytes.domain_map  # (256,) → domain idx
    counts = torch.bincount(dm, minlength=net.astrocytes.n_astrocytes)
    assert torch.all(counts == 16), f"domain exc counts: {counts.unique()}"
    assert net.n_exc // net.n_inh == 4


def test_regression_unaffected_without_flag():
    """Без флага _input_topology маски input→exc плотные (conn_prob=0.8
    из baseline _override_input_conn_prob), НЕ топографические."""
    cfg = load_config("configs/baseline.yaml")
    assert "_input_topology" not in cfg
    torch.manual_seed(42)
    net = ACMSNNNetwork(config=cfg)
    m = net.syn_input_exc.mask
    # baseline: _override_input_conn_prob=0.8 → плотная случайная маска,
    # строки имеют сильно больше 4 единиц (≈0.8×256).
    row_sums = m.sum(dim=1)
    assert row_sums.float().mean() > 100, (
        f"без флага маска должна быть плотной, mean={row_sums.float().mean()}")
