"""Тесты для experiments/snan/protocol.py.

Smoke-тесты на МАЛЕНЬКИХ конфигурациях (1 паттерн × 5 reps × 50 мс)
чтобы тесты были < 30 сек.
"""
from __future__ import annotations

import torch

from experiments.snan.protocol import (
    PretrainConfig, TestingConfig,
    run_pretrain, run_sustained_testing, run_cued_testing,
    _correlation,
)


def _make_tiny_net():
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config
    cfg = load_config("configs/baseline.yaml")
    torch.manual_seed(42)
    net = ACMSNNNetwork(config=cfg)
    return net, cfg


def test_run_pretrain_returns_correct_shape():
    """run_pretrain возвращает w_base_after (n_exc, n_exc) и imprints (n_exc,)
    для каждого паттерна."""
    net, cfg = _make_tiny_net()
    dt = float(cfg["simulation"]["dt"])

    config = PretrainConfig(
        pattern_names=["K", "A"],
        presentations_per_pattern=2,
        presentation_duration_ms=50,
        inter_pattern_pause_ms=20,
        active_rate_hz=95.0,
        inactive_rate_hz=10.0,
        gamma=0.0,
        stdp_enabled=True,
        seed=42,
        imprint_window_ms=(0, 50),
    )
    res = run_pretrain(net, config, dt=dt)

    assert "w_base_after" in res
    assert "imprints" in res
    assert "pretrain_summary" in res

    assert res["w_base_after"].shape == (net.n_exc, net.n_exc)
    assert set(res["imprints"].keys()) == {"K", "A"}
    for pname, imp in res["imprints"].items():
        assert imp.shape == (net.n_exc,), (
            f"imprint[{pname}] shape={imp.shape}, expected ({net.n_exc},)")
        assert imp.dtype == torch.float32


def test_run_sustained_testing_structure():
    """run_sustained_testing возвращает корректную структуру result."""
    net, cfg = _make_tiny_net()
    dt = float(cfg["simulation"]["dt"])

    # tiny pretrain.
    pre_cfg = PretrainConfig(
        pattern_names=["K", "A"], presentations_per_pattern=1,
        presentation_duration_ms=20, inter_pattern_pause_ms=10,
        seed=42, imprint_window_ms=(0, 20),
    )
    pre = run_pretrain(net, pre_cfg, dt=dt)

    test_cfg = TestingConfig(
        pattern_names=["K", "A"],
        cue_duration_ms=20, warmup_duration_ms=20, pause_after_cue_ms=10,
        measurement_window_ms=(0, 20),
        noise_levels=[0.0, 0.2],
        n_reps_per_condition=2,
        gamma=2.0, stdp_enabled=False, seed=42,
    )
    res = run_sustained_testing(net, test_cfg, pre["imprints"], dt=dt)

    assert "per_pattern" in res
    assert set(res["per_pattern"].keys()) == {"K", "A"}
    for pname in ["K", "A"]:
        assert set(res["per_pattern"][pname].keys()) == {
            "noise_0.00", "noise_0.20"
        }
        for nl_key in res["per_pattern"][pname]:
            reps = res["per_pattern"][pname][nl_key]
            assert len(reps) == 2
            for rb in reps:
                assert "corr_with_target" in rb
                assert "corr_with_others" in rb
                assert "a_astro_mean_during_window" in rb
                assert "wall_time_sec" in rb
                # corr_with_others не содержит target.
                assert pname not in rb["corr_with_others"]


def test_imprint_consistency():
    """Imprint после pretrain имеет ненулевые значения хотя бы у части
    нейронов (паттерн действительно активирует сеть)."""
    net, cfg = _make_tiny_net()
    dt = float(cfg["simulation"]["dt"])

    config = PretrainConfig(
        pattern_names=["0"],   # densest pattern (50%)
        presentations_per_pattern=3, presentation_duration_ms=200,
        inter_pattern_pause_ms=50, active_rate_hz=95.0,
        inactive_rate_hz=10.0, seed=42, imprint_window_ms=(50, 200),
    )
    res = run_pretrain(net, config, dt=dt)
    imp = res["imprints"]["0"]
    # Хотя бы 5% нейронов должны спайковать (>1 Hz).
    sparsity = float((imp > 1.0).float().mean())
    assert sparsity > 0.05, (
        f"imprint sparsity={sparsity} too low — паттерн почти не "
        f"активировал сеть"
    )


def test_run_cued_testing_rejects_long_cue():
    """run_cued_testing должен ругаться, если cue_duration_ms > 500."""
    net, cfg = _make_tiny_net()
    dt = float(cfg["simulation"]["dt"])

    pre_cfg = PretrainConfig(
        pattern_names=["K"], presentations_per_pattern=1,
        presentation_duration_ms=20, inter_pattern_pause_ms=10,
        imprint_window_ms=(0, 20),
    )
    pre = run_pretrain(net, pre_cfg, dt=dt)

    bad_cfg = TestingConfig(
        pattern_names=["K"],
        cue_duration_ms=2000, warmup_duration_ms=20, pause_after_cue_ms=10,
        measurement_window_ms=(0, 20), noise_levels=[0.0],
        n_reps_per_condition=1, gamma=0.0, stdp_enabled=False,
    )
    try:
        run_cued_testing(net, bad_cfg, pre["imprints"], dt=dt)
        raise AssertionError("Должен был упасть с ValueError")
    except ValueError:
        pass


def test_correlation_helper():
    """_correlation возвращает Pearson coefficient в [-1, 1]."""
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    b = torch.tensor([2.0, 4.0, 6.0, 8.0])
    assert abs(_correlation(a, b) - 1.0) < 1e-6
    assert abs(_correlation(a, -b) - (-1.0)) < 1e-6
    # Identical tensor → corr 1.
    assert abs(_correlation(a, a) - 1.0) < 1e-6
    # Constant vector → corr 0 (divizor=0 → return 0).
    c = torch.zeros(4)
    assert _correlation(a, c) == 0.0
