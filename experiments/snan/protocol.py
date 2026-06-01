"""SNAN-протокол для Этапа 8 part B.

Реализует:
* PretrainConfig + run_pretrain — γ=0, STDP on, sustained по 7 паттернам.
* TestingConfig + run_sustained_testing — длинная стимуляция (2 сек),
  окно [700, 2000] мс, активация астроцитов.
* run_cued_testing — короткая стимуляция (200 мс) для negative control,
  окно [50, 200] мс.

Зависит от:
* network.acm_snn.ACMSNNNetwork с методом set_gamma(value)
* learning.stdp.STDPLearner с set_learning_enabled(bool)
* experiments.snan.patterns.PATTERNS, to_input_vector
* experiments.snan.cue.apply_salt_and_pepper

Все три функции (pretrain, sustained_testing, cued_testing) принимают
готовую сеть `net` и не правят production-код. Управление γ и STDP-флагом —
через методы set_gamma / set_learning_enabled.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from experiments.snan.cue import apply_salt_and_pepper
from experiments.snan.patterns import PATTERNS, to_input_vector


# =========================================================================
# Конфиги
# =========================================================================


@dataclass
class PretrainConfig:
    """Конфиг pretrain-фазы (B.2).

    Default по TASK §2 / §5.2. Все длительности в мс.
    """
    pattern_names: list[str]
    presentations_per_pattern: int = 150
    presentation_duration_ms: int = 200
    inter_pattern_pause_ms: int = 50
    active_rate_hz: float = 95.0
    inactive_rate_hz: float = 10.0
    gamma: float = 0.0
    stdp_enabled: bool = True
    seed: int = 42
    # Окно для расчёта imprint в ПОСЛЕДНЕМ предъявлении каждого паттерна.
    imprint_window_ms: tuple[int, int] = (50, 200)


@dataclass
class TestingConfig:
    """Конфиг testing-фазы (B.3 sustained и B.4 cued).

    Default — sustained вариант (TASK §5.3). Для cued вызывается с
    cue_duration_ms=200 и measurement_window_ms=(50, 200).
    """
    # __test__ = False говорит pytest не собирать этот класс как тестовый
    # (имя Testing* совпадает с pytest naming convention).
    __test__ = False
    pattern_names: list[str]
    cue_duration_ms: int = 2000
    warmup_duration_ms: int = 6000
    pause_after_cue_ms: int = 1000
    measurement_window_ms: tuple[int, int] = (700, 2000)
    warmup_rate_hz: float = 10.0
    active_rate_hz: float = 95.0
    inactive_rate_hz: float = 10.0
    noise_levels: list[float] = field(
        default_factory=lambda: [0.0, 0.1, 0.2, 0.3])
    n_reps_per_condition: int = 3
    gamma: float = 2.0
    stdp_enabled: bool = False
    seed: int = 42


# =========================================================================
# Низкоуровневые утилиты
# =========================================================================


def _set_gamma(net, value: float) -> None:
    """Обёртка вокруг net.set_gamma() с fallback на прямой доступ."""
    if hasattr(net, "set_gamma"):
        net.set_gamma(value)
    else:
        gamma_attr = net.astrocytes.gamma
        if isinstance(gamma_attr, torch.Tensor):
            net.astrocytes.gamma.fill_(float(value))
        else:
            net.astrocytes.gamma = float(value)


def _poisson_dual(
    input_vec: torch.Tensor,
    active_rate_hz: float,
    inactive_rate_hz: float,
    dt_ms: float,
    rng: torch.Generator,
) -> torch.Tensor:
    """Poisson с двумя rates (active/inactive пиксели)."""
    rate = input_vec * active_rate_hz + (1.0 - input_vec) * inactive_rate_hz
    prob = rate * (dt_ms * 1e-3)
    return (torch.rand(input_vec.shape[0], generator=rng) < prob).float()


def _correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation между двумя 1D-тензорами."""
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).item()
    if denom < 1e-12:
        return 0.0
    return float((a * b).sum().item() / denom)


def _warmup(
    net,
    duration_ms: float,
    dt: float,
    rate_hz_all: float,
    rng: torch.Generator,
) -> None:
    """Warm-up на нейтральном Poisson входе (одинаковый rate на всех 64)."""
    n_steps = int(round(duration_ms / dt))
    prob = rate_hz_all * dt * 1e-3
    for _ in range(n_steps):
        spk = (torch.rand(net.n_input, generator=rng) < prob).float()
        net.step(spk, learn=True)


# =========================================================================
# Pretrain
# =========================================================================


def run_pretrain(
    net,
    config: PretrainConfig,
    dt: float,
) -> dict[str, Any]:
    """Pretrain-фаза: γ=0, STDP on, sustained по N паттернам.

    Returns
    -------
    dict с ключами:
        'w_base_after': torch.Tensor (n_exc, n_exc) — финальные веса
        'imprints': dict[str, torch.Tensor] — для каждого паттерна,
            вектор (n_exc,) mean firing rate в окне imprint_window_ms
            ПОСЛЕДНЕГО предъявления этого паттерна.
        'pretrain_summary': dict с числами (wall_time, Δw, mean_rate, ...)
    """
    _set_gamma(net, config.gamma)
    net.stdp_ee.set_learning_enabled(config.stdp_enabled)
    net.reset()

    presentation_steps = int(round(config.presentation_duration_ms / dt))
    silence_steps = int(round(config.inter_pattern_pause_ms / dt))
    w0 = int(round(config.imprint_window_ms[0] / dt))
    w1 = int(round(config.imprint_window_ms[1] / dt))
    window_s = (config.imprint_window_ms[1] - config.imprint_window_ms[0]) / 1000.0
    zero_in = torch.zeros(net.n_input)

    # Сборка случайного порядка предъявлений.
    order: list[str] = []
    for name in config.pattern_names:
        order.extend([name] * config.presentations_per_pattern)
    rnd = random.Random(config.seed)
    rnd.shuffle(order)

    # Найдём индексы ПОСЛЕДНЕГО предъявления каждого паттерна.
    last_idx_for_pattern: dict[str, int] = {}
    for i, name in enumerate(order):
        last_idx_for_pattern[name] = i

    # Imprint accumulator для каждого паттерна.
    imprints_accum: dict[str, torch.Tensor] = {
        name: torch.zeros(net.n_exc) for name in config.pattern_names
    }

    rng = torch.Generator(); rng.manual_seed(config.seed + 1)
    w_before = net.syn_exc_exc.w_base.detach().clone()

    total_input = total_exc = total_inh = 0
    pretrain_steps_total = 0
    t0 = time.perf_counter()

    for i, name in enumerate(order):
        input_vec = to_input_vector(PATTERNS[name])
        is_last_for_pattern = (i == last_idx_for_pattern[name])
        for s in range(presentation_steps):
            spk = _poisson_dual(input_vec, config.active_rate_hz,
                                config.inactive_rate_hz, dt, rng)
            res = net.step(spk, learn=True)
            total_input += int(spk.sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            total_inh += int(res["inh_spikes"].sum().item())
            pretrain_steps_total += 1
            if is_last_for_pattern and w0 <= s < w1:
                imprints_accum[name] += res["exc_spikes"]
        # silence
        for _ in range(silence_steps):
            res = net.step(zero_in, learn=True)
            total_inh += int(res["inh_spikes"].sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            pretrain_steps_total += 1

    wall = time.perf_counter() - t0
    pretrain_duration_s = pretrain_steps_total * dt / 1000.0
    mean_exc_rate = total_exc / (net.n_exc * pretrain_duration_s)
    mean_inh_rate = total_inh / (net.n_inh * pretrain_duration_s)

    # Imprints в Гц.
    imprints = {
        name: (acc / window_s) for name, acc in imprints_accum.items()
    }

    w_after = net.syn_exc_exc.w_base.detach().clone()
    mask = net.syn_exc_exc.mask
    w_active_before = w_before[mask > 0]
    w_active_after = w_after[mask > 0]
    delta = w_active_after - w_active_before

    w_min = float(net.syn_exc_exc.w_min)
    w_max = float(net.syn_exc_exc.w_max)
    third = (w_max - w_min) / 3
    low_cut = w_min + third
    high_cut = w_max - third
    frac_low = float((w_active_after < low_cut).float().mean())
    frac_high = float((w_active_after >= high_cut).float().mean())

    summary = {
        "wall_time_sec": round(wall, 2),
        "n_presentations_total": len(order),
        "pretrain_duration_s": round(pretrain_duration_s, 4),
        "total_input_spikes": total_input,
        "total_exc_spikes": total_exc,
        "total_inh_spikes": total_inh,
        "mean_exc_rate_during_pretrain_hz": round(mean_exc_rate, 4),
        "mean_inh_rate_during_pretrain_hz": round(mean_inh_rate, 4),
        "w_base_mean_before": round(float(w_active_before.mean()), 6),
        "w_base_std_before": round(float(w_active_before.std()), 6),
        "w_base_mean_after": round(float(w_active_after.mean()), 6),
        "w_base_std_after": round(float(w_active_after.std()), 6),
        "w_base_min_after": round(float(w_active_after.min()), 6),
        "w_base_max_after": round(float(w_active_after.max()), 6),
        "delta_w_mean": round(float(delta.mean()), 8),
        "delta_w_std": round(float(delta.std()), 8),
        "fraction_low_after": round(frac_low, 4),
        "fraction_high_after": round(frac_high, 4),
        "imprint_summary": {
            name: {
                "mean_hz": round(float(imp.mean()), 4),
                "max_hz": round(float(imp.max()), 4),
                "sparsity_above_1hz": round(
                    float((imp > 1.0).float().mean()), 4),
            }
            for name, imp in imprints.items()
        },
    }

    return {
        "w_base_after": w_after,
        "imprints": imprints,
        "pretrain_summary": summary,
    }


# =========================================================================
# Testing — общий код для sustained и cued
# =========================================================================


def _run_testing(
    net,
    config: TestingConfig,
    imprints: dict[str, torch.Tensor],
    dt: float,
) -> dict[str, Any]:
    """Общая реализация testing-фазы. cue_duration и measurement_window
    задаются через config.

    Структура результата:
        {
            'per_pattern': {
                pattern_name: {
                    f'noise_{nl:.1f}': [
                        {rep: int, corr_with_target: float,
                         corr_others: dict, a_astro_*, ...}
                    ]
                }
            },
            'config': asdict(config),
            'wall_time_sec': float,
        }
    """
    _set_gamma(net, config.gamma)
    net.stdp_ee.set_learning_enabled(config.stdp_enabled)

    cue_steps = int(round(config.cue_duration_ms / dt))
    warmup_steps = int(round(config.warmup_duration_ms / dt))
    pause_steps = int(round(config.pause_after_cue_ms / dt))
    w0 = int(round(config.measurement_window_ms[0] / dt))
    w1 = int(round(config.measurement_window_ms[1] / dt))
    window_s = (config.measurement_window_ms[1]
                - config.measurement_window_ms[0]) / 1000.0
    zero_in = torch.zeros(net.n_input)
    warm_prob = config.warmup_rate_hz * dt * 1e-3

    per_pattern: dict[str, Any] = {}
    t0_total = time.perf_counter()

    for p_idx, pname in enumerate(config.pattern_names):
        per_pattern[pname] = {}
        original_pattern = PATTERNS[pname]

        for nl_idx, nl in enumerate(config.noise_levels):
            nl_key = f"noise_{nl:.2f}"
            per_pattern[pname][nl_key] = []

            for rep in range(config.n_reps_per_condition):
                rep_seed = config.seed + 100 * (p_idx * 100 + nl_idx * 10 + rep)

                # Reset network state перед каждым cue.
                net.reset()

                # Warm-up.
                warm_rng = torch.Generator()
                warm_rng.manual_seed(rep_seed)
                for _ in range(warmup_steps):
                    spk = (torch.rand(net.n_input, generator=warm_rng)
                           < warm_prob).float()
                    net.step(spk, learn=True)

                # Apply salt-and-pepper к битмапе.
                np_rng = np.random.default_rng(rep_seed + 1)
                noisy_bitmap = apply_salt_and_pepper(
                    original_pattern, nl, np_rng)
                input_vec = to_input_vector(noisy_bitmap)

                # Cue.
                cue_rng = torch.Generator()
                cue_rng.manual_seed(rep_seed + 2)
                accum = torch.zeros(net.n_exc)
                a_astro_at_start = a_astro_at_end = None
                a_astro_window: list[float] = []
                exc_in_window = 0
                t0_iter = time.perf_counter()

                for s in range(cue_steps):
                    spk = _poisson_dual(input_vec, config.active_rate_hz,
                                        config.inactive_rate_hz, dt, cue_rng)
                    res = net.step(spk, learn=True)
                    if w0 <= s < w1:
                        accum += res["exc_spikes"]
                        exc_in_window += int(res["exc_spikes"].sum())
                        a_v = float(net.astrocytes.a_astro.mean())
                        a_astro_window.append(a_v)
                        if s == w0:
                            a_astro_at_start = a_v
                        if s == w1 - 1:
                            a_astro_at_end = a_v

                # Pause (выводит из cue в нейтральный режим).
                for _ in range(pause_steps):
                    net.step(zero_in, learn=True)

                wall_iter = time.perf_counter() - t0_iter

                recall_vec = accum / window_s  # Hz
                target_imprint = imprints[pname]
                corr_target = _correlation(recall_vec, target_imprint)
                corr_others = {
                    other: _correlation(recall_vec, imprints[other])
                    for other in config.pattern_names if other != pname
                }
                mean_exc_rate_window = (
                    exc_in_window / (net.n_exc * window_s)
                    if window_s > 0 else 0.0
                )

                per_pattern[pname][nl_key].append({
                    "rep": rep,
                    "corr_with_target": round(corr_target, 4),
                    "corr_with_others": {k: round(v, 4)
                                         for k, v in corr_others.items()},
                    "a_astro_mean_during_window": round(
                        float(np.mean(a_astro_window)) if a_astro_window
                        else 0.0, 6),
                    "a_astro_at_window_start": round(
                        a_astro_at_start if a_astro_at_start is not None
                        else 0.0, 6),
                    "a_astro_at_window_end": round(
                        a_astro_at_end if a_astro_at_end is not None
                        else 0.0, 6),
                    "mean_exc_rate_during_window_hz": round(
                        mean_exc_rate_window, 4),
                    "wall_time_sec": round(wall_iter, 3),
                })

    wall_total = time.perf_counter() - t0_total

    return {
        "per_pattern": per_pattern,
        "wall_time_sec": round(wall_total, 2),
        "config": {
            "cue_duration_ms": config.cue_duration_ms,
            "warmup_duration_ms": config.warmup_duration_ms,
            "measurement_window_ms": list(config.measurement_window_ms),
            "active_rate_hz": config.active_rate_hz,
            "inactive_rate_hz": config.inactive_rate_hz,
            "noise_levels": list(config.noise_levels),
            "n_reps_per_condition": config.n_reps_per_condition,
            "gamma": config.gamma,
            "stdp_enabled": config.stdp_enabled,
            "pattern_names": list(config.pattern_names),
            "seed": config.seed,
        },
    }


def run_sustained_testing(
    net,
    config: TestingConfig,
    imprints: dict[str, torch.Tensor],
    dt: float,
) -> dict[str, Any]:
    """Sustained testing: 2 сек cue, окно [700, 2000] мс.

    Конфиг по умолчанию из TestingConfig подходит для sustained.
    Можно вызвать и с custom конфигом.
    """
    return _run_testing(net, config, imprints, dt)


def run_cued_testing(
    net,
    config: TestingConfig,
    imprints: dict[str, torch.Tensor],
    dt: float,
) -> dict[str, Any]:
    """Cued testing (negative control): 200 мс cue, окно [50, 200] мс.

    Перед вызовом убедитесь, что config имеет cue_duration_ms=200 и
    measurement_window_ms=(50, 200) — иначе это не cued, а обычный
    testing.
    """
    if config.cue_duration_ms > 500:
        raise ValueError(
            f"run_cued_testing called with cue_duration_ms="
            f"{config.cue_duration_ms} > 500. Это не cued. Используйте "
            f"run_sustained_testing или передайте корректный config."
        )
    return _run_testing(net, config, imprints, dt)
