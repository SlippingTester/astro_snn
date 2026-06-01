"""Тесты domain_layout (Этап 8 PATCH block2d, изолированный флаг).

linear (default) — бит-в-бит arange//16. block2d — 2D-квадраты 4×4
решётки 16×16, согласованные с astrocyte adjacency.
"""
from __future__ import annotations

import copy

import torch

from astrocytes.astrocyte import AstrocyteLayer
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


def test_linear_default_unchanged():
    """Без флага domain_map == arange(256)//16 (бит-в-бит старое)."""
    a = AstrocyteLayer(n_excitatory=256, domain_size=4)
    assert a.domain_layout == "linear"
    assert torch.equal(a.domain_map, torch.arange(256) // 16)


def test_linear_via_net_default():
    """ACMSNNNetwork без _domain_layout → linear domain_map."""
    cfg = load_config("configs/baseline.yaml")
    assert "_domain_layout" not in cfg
    torch.manual_seed(42)
    net = ACMSNNNetwork(config=cfg)
    assert torch.equal(net.astrocytes.domain_map, torch.arange(256) // 16)


def test_block2d_shape():
    """block2d: 16 уникальных доменов, каждый ровно 16 exc."""
    a = AstrocyteLayer(n_excitatory=256, domain_size=4,
                       domain_layout="block2d")
    dm = a.domain_map
    assert dm.shape == (256,)
    vals = torch.unique(dm)
    assert len(vals) == 16
    counts = torch.bincount(dm, minlength=16)
    assert torch.all(counts == 16), f"counts: {counts.tolist()}"


def test_block2d_is_quad():
    """Для домена d все exc образуют 4×4 quad в решётке 16×16:
    ei∈[4di,4di+4), ej∈[4dj,4dj+4), где di=d//4, dj=d%4."""
    a = AstrocyteLayer(n_excitatory=256, domain_size=4,
                       domain_layout="block2d")
    dm = a.domain_map
    for d in range(16):
        di, dj = d // 4, d % 4
        exc = torch.nonzero(dm == d).flatten().tolist()
        assert len(exc) == 16
        for idx in exc:
            ei, ej = idx // 16, idx % 16
            assert 4 * di <= ei < 4 * di + 4, f"d={d} idx={idx} ei={ei}"
            assert 4 * dj <= ej < 4 * dj + 4, f"d={d} idx={idx} ej={ej}"


def test_block2d_adj_consistent():
    """Соседние по adj домены имеют пространственно смежные quad-блоки
    (центры доменов в решётке 4×4 отстоят на 1 по строке/столбцу)."""
    a = AstrocyteLayer(n_excitatory=256, domain_size=4,
                       domain_layout="block2d")
    adj = a.adj
    dm = a.domain_map

    def _center(d):
        exc = torch.nonzero(dm == d).flatten()
        ei = (exc // 16).float().mean()
        ej = (exc % 16).float().mean()
        return ei.item(), ej.item()

    for i in range(16):
        for j in torch.nonzero(adj[i] > 0).flatten().tolist():
            ci, cj = _center(i)
            cj_i, cj_j = _center(j)
            # смежные домены: ровно один из (Δei,Δej) равен 4, другой 0
            dei, dej = abs(ci - cj_i), abs(cj - cj_j)
            assert (abs(dei - 4) < 1e-6 and dej < 1e-6) or \
                   (dei < 1e-6 and abs(dej - 4) < 1e-6), (
                f"adj {i}-{j}: Δei={dei} Δej={dej} не 4-смежны")


def test_block2d_via_net():
    """ACMSNNNetwork с cfg['_domain_layout']='block2d' → block2d."""
    cfg = copy.deepcopy(load_config("configs/baseline.yaml"))
    cfg["_domain_layout"] = "block2d"
    torch.manual_seed(42)
    net = ACMSNNNetwork(config=cfg)
    dm = net.astrocytes.domain_map
    assert not torch.equal(dm, torch.arange(256) // 16)
    assert torch.all(torch.bincount(dm, minlength=16) == 16)


def test_block2d_rejects_non_square():
    """block2d с неквадратным n_exc → ValueError."""
    try:
        AstrocyteLayer(n_excitatory=200, domain_size=4,
                       domain_layout="block2d")
        raise AssertionError("должен был упасть")
    except ValueError:
        pass
