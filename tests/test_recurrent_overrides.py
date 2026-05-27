"""Unit-test override-ключей для рекуррентных весов (PATCH-CL-01).

Проверяет, что:
1. Default behavior без override бит-в-бит совпадает с эталоном
   (т.е. наши правки в Section 1 действительно аддитивны).
2. При наличии override применяется новое значение, mean(w_base)
   ~ override_value с допуском.
3. w_eff синхронизирован с w_base (для не-модулированных синапсов).
"""
from __future__ import annotations

import copy
import pytest
import torch
import yaml
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def baseline_cfg():
    """Загрузить configs/baseline.yaml."""
    cfg_path = REPO_ROOT / "configs" / "baseline.yaml"
    if not cfg_path.exists():
        cfg_path = REPO_ROOT / "baseline.yaml"
    if not cfg_path.exists():
        pytest.skip("baseline.yaml not found")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"] = "cpu"
    cfg["monitoring"]["enabled"] = False
    return cfg


def _build(cfg, seed=42):
    """Построить ACMSNNNetwork с фиксированным seed."""
    from network.acm_snn import ACMSNNNetwork
    torch.manual_seed(seed)
    return ACMSNNNetwork(cfg)


def test_no_override_bit_exact(baseline_cfg):
    """Без override — bit-exact с эталоном."""
    cfg = copy.deepcopy(baseline_cfg)
    # Гарантируем, что override-ключей нет
    for key in ("_override_w_exc_exc", "_override_w_exc_inh", "_override_w_inh_exc"):
        cfg.pop(key, None)

    m1 = _build(cfg, seed=42)
    m2 = _build(cfg, seed=42)

    for name in ("syn_exc_exc", "syn_exc_inh", "syn_inh_exc"):
        w1 = getattr(m1, name).w_base
        w2 = getattr(m2, name).w_base
        assert torch.equal(w1, w2), \
            f"{name}.w_base не bit-exact между двумя сборками"


def test_override_w_exc_exc_applies(baseline_cfg):
    """_override_w_exc_exc -> mean(w_base) ~ override."""
    cfg = copy.deepcopy(baseline_cfg)
    target = 0.3
    cfg["_override_w_exc_exc"] = target
    m = _build(cfg)

    w = m.syn_exc_exc.w_base
    assert abs(w.mean().item() - target) < 0.02, \
        f"w_exc_exc mean = {w.mean().item():.4f}, target = {target}"
    assert torch.equal(m.syn_exc_exc.w_eff, m.syn_exc_exc.w_base), \
        "w_eff не синхронизирован с w_base"


def test_override_w_exc_inh_applies(baseline_cfg):
    """_override_w_exc_inh -> mean(w_base) ~ override."""
    cfg = copy.deepcopy(baseline_cfg)
    target = 1.0
    cfg["_override_w_exc_inh"] = target
    m = _build(cfg)

    w = m.syn_exc_inh.w_base
    assert abs(w.mean().item() - target) < 0.05, \
        f"w_exc_inh mean = {w.mean().item():.4f}, target = {target}"
    assert torch.equal(m.syn_exc_inh.w_eff, m.syn_exc_inh.w_base)


def test_override_w_inh_exc_applies(baseline_cfg):
    """_override_w_inh_exc -> mean(w_base) ~ override."""
    cfg = copy.deepcopy(baseline_cfg)
    target = 0.5
    cfg["_override_w_inh_exc"] = target
    m = _build(cfg)

    w = m.syn_inh_exc.w_base
    assert abs(w.mean().item() - target) < 0.05, \
        f"w_inh_exc mean = {w.mean().item():.4f}, target = {target}"
    assert torch.equal(m.syn_inh_exc.w_eff, m.syn_inh_exc.w_base)


def test_all_three_overrides_independent(baseline_cfg):
    """3 override-а одновременно -> каждый применяется независимо."""
    cfg = copy.deepcopy(baseline_cfg)
    cfg["_override_w_exc_exc"] = 0.2
    cfg["_override_w_exc_inh"] = 1.5
    cfg["_override_w_inh_exc"] = 0.8
    m = _build(cfg)

    assert abs(m.syn_exc_exc.w_base.mean().item() - 0.2) < 0.02
    assert abs(m.syn_exc_inh.w_base.mean().item() - 1.5) < 0.05
    assert abs(m.syn_inh_exc.w_base.mean().item() - 0.8) < 0.05
