"""Регрессионные тесты ACM-SNN, добавленные на Этапе 0.

* `test_fast_smoke` — быстрая проверка детерминизма (~2 секунды на CPU).
  Гоняется на каждом коммите. Маркер: `smoke`.

* `test_full_regression` — полный канонический эксперимент 5.2v3
  (~25–30 минут на CPU). Маркеры: `regression`, `slow`. По умолчанию
  исключён из `pytest tests/`. Запускается явно: `pytest -m regression`.
"""

import json
from pathlib import Path

import pytest
import torch

from network.acm_snn import ACMSNNNetwork
from utils.config import load_config

ROOT = Path(__file__).resolve().parent.parent
BASELINE_CFG = ROOT / "configs" / "baseline.yaml"
BASELINE_JSON = ROOT / "baseline_metrics.json"

# === Эталоны для test_fast_smoke ===
#
# Получены одним прогоном на gpu-migration после Этапа 0,
# конфиг configs/baseline.yaml, seed=42, 1000 шагов, периодический вход
# `input_spikes[::10, 0] = 1.0`.
# Если значения изменились — это означает регрессию в численном
# поведении сети. Не править эталоны без обсуждения.

_SMOKE_EXPECTED_V_FIRST_10 = [
    -64.99845123291016,
    -64.99555206298828,
    -64.99147033691406,
    -64.98636627197266,
    -64.98037719726562,
    -64.97362518310547,
    -64.96621704101562,
    -64.95825958251953,
    -64.94983673095703,
    -64.94103240966797,
]
_SMOKE_EXPECTED_TOTAL_SPIKES_E = 8
_SMOKE_EXPECTED_W_EFF_MEAN = 0.5001192092895508


def _make_smoke_input(n_steps, n_input):
    """Детерминированный вход для smoke: периодический спайк на нейрон 0."""
    input_spikes = torch.zeros(n_steps, n_input)
    input_spikes[::10, 0] = 1.0
    return input_spikes


def _run_smoke(n_steps=1000):
    """Прогнать сеть на n_steps с baseline-конфигом и вернуть history."""
    torch.manual_seed(42)
    config = load_config(BASELINE_CFG)
    n_input = config["architecture"]["n_input"]
    net = ACMSNNNetwork(config)
    input_spikes = _make_smoke_input(n_steps, n_input)
    return net.run(input_spikes, learn=True), config


@pytest.mark.smoke
def test_fast_smoke():
    """1000 шагов, проверяет три ключевые величины с допуском 1e-6."""
    history, _ = _run_smoke(n_steps=1000)

    v0 = history["exc_v"][:, 0][:10].tolist()
    for i, (got, want) in enumerate(zip(v0, _SMOKE_EXPECTED_V_FIRST_10)):
        assert abs(got - want) < 1e-6, (
            f"exc_v[0][{i}] mismatch: got={got!r}, want={want!r}"
        )

    total_spikes_e = int(history["exc_spikes"].sum().item())
    assert total_spikes_e == _SMOKE_EXPECTED_TOTAL_SPIKES_E, (
        f"total exc spikes: got={total_spikes_e}, "
        f"want={_SMOKE_EXPECTED_TOTAL_SPIKES_E}"
    )

    w_eff_mean = float(history["w_eff_mean"][-1])
    assert abs(w_eff_mean - _SMOKE_EXPECTED_W_EFF_MEAN) < 1e-6, (
        f"final w_eff_mean: got={w_eff_mean!r}, "
        f"want={_SMOKE_EXPECTED_W_EFF_MEAN!r}"
    )


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gpu_smoke():
    """Регрессия на GPU: детерминизм + близость к CPU.

    Проверяет:
    1. Что модель корректно работает на GPU без device mismatch errors.
    2. Что два прогона на GPU с одним seed дают идентичные результаты.
    3. Что результаты GPU близки к CPU в пределах 1e-5 (float32).
    4. Что спайки на GPU и CPU точно совпадают (целочисленные пороги).
    """
    config = load_config(BASELINE_CFG)
    n_input = config["architecture"]["n_input"]

    # Детерминированный вход (тот же что в test_fast_smoke)
    input_spikes = torch.zeros(1000, n_input)
    input_spikes[::10, 0] = 1.0

    # Два прогона на GPU
    torch.manual_seed(42)
    net_gpu_1 = ACMSNNNetwork(config).to('cuda:0')
    history_gpu_1 = net_gpu_1.run(input_spikes.to('cuda:0'), learn=True)

    torch.manual_seed(42)
    net_gpu_2 = ACMSNNNetwork(config).to('cuda:0')
    history_gpu_2 = net_gpu_2.run(input_spikes.to('cuda:0'), learn=True)

    # Проверка детерминизма GPU
    v_diff = (
        history_gpu_1["exc_v"] - history_gpu_2["exc_v"]
    ).abs().max().item()
    assert v_diff < 1e-9, f"GPU non-deterministic: max v diff = {v_diff}"

    spikes_diff = (
        history_gpu_1["exc_spikes"] - history_gpu_2["exc_spikes"]
    ).abs().max().item()
    assert spikes_diff == 0, f"GPU non-deterministic spikes: diff = {spikes_diff}"

    # Сравнение с CPU
    torch.manual_seed(42)
    net_cpu = ACMSNNNetwork(config)
    history_cpu = net_cpu.run(input_spikes, learn=True)

    v_cpu_gpu_diff = (
        history_gpu_1["exc_v"].cpu() - history_cpu["exc_v"]
    ).abs().max().item()
    assert v_cpu_gpu_diff < 1e-5, (
        f"GPU diverges from CPU: max v diff = {v_cpu_gpu_diff}. "
        f"Expected < 1e-5 for float32."
    )

    # Спайки должны совпадать точно (целочисленные пороги)
    spikes_cpu_gpu_diff = (
        history_gpu_1["exc_spikes"].cpu() - history_cpu["exc_spikes"]
    ).abs().max().item()
    assert spikes_cpu_gpu_diff == 0, (
        f"Spike counts diverge between CPU and GPU: diff = {spikes_cpu_gpu_diff}. "
        f"This may indicate a bug in spike threshold logic on GPU."
    )


@pytest.mark.regression
@pytest.mark.slow
def test_full_regression():
    """Полная регрессия: прогон acm_vs_snn.run_canonical и сверка с baseline_metrics.json.

    Время выполнения: ~25–30 минут на CPU. Запускается явно:
    `pytest tests/test_smoke.py -m regression`.
    """
    assert BASELINE_JSON.exists(), (
        f"{BASELINE_JSON} missing — сначала запусти "
        "experiments/acm_vs_snn.py для фиксации baseline."
    )

    expected = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))["metrics"]

    from experiments.acm_vs_snn import run_canonical

    actual = run_canonical(seed=42)

    TOLERANCE = 1e-6
    for net in ("acm_snn", "snn_baseline"):
        for key, v_exp in expected[net].items():
            v_act = actual[net][key]
            diff = abs(v_act - v_exp)
            rel = diff / max(abs(v_exp), 1e-12)
            assert diff < TOLERANCE or rel < TOLERANCE, (
                f"{net}.{key}: expected={v_exp}, actual={v_act}, "
                f"diff={diff}, rel={rel}"
            )


@pytest.mark.regression_block2d
@pytest.mark.slow
def test_full_regression_block2d():
    """Регрессия для domain_layout=block2d (Этап 8 PATCH block2d).

    Сверяет canonical-прогон в block2d-режиме с
    baseline_metrics_block2d.json. Linear-эталон
    (baseline_metrics.json) НЕ затрагивается. Запуск:
    `pytest tests/test_smoke.py -m regression_block2d`.
    """
    b2d_json = ROOT / "baseline_metrics_block2d.json"
    assert b2d_json.exists(), (
        f"{b2d_json} missing — сначала "
        "python -m experiments.snan.gen_block2d_baseline"
    )
    expected = json.loads(b2d_json.read_text(encoding="utf-8"))["metrics"]

    from experiments.snan.gen_block2d_baseline import run_canonical_layout

    actual = run_canonical_layout("block2d", seed=42)

    TOLERANCE = 1e-6
    for net in ("acm_snn", "snn_baseline"):
        for key, v_exp in expected[net].items():
            v_act = actual[net][key]
            diff = abs(v_act - v_exp)
            rel = diff / max(abs(v_exp), 1e-12)
            assert diff < TOLERANCE or rel < TOLERANCE, (
                f"block2d {net}.{key}: expected={v_exp}, "
                f"actual={v_act}, diff={diff}, rel={rel}"
            )
