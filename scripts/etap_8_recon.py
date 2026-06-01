"""Скрипт разведки Этапа 8 (часть A).

Запускает суб-эксперименты A1–A5 и сохраняет результаты в
``results/etap_8_recon.json`` + plots в ``results/etap_8_recon/``.

A1 — анализ паттернов (density, overlap, Hamming, plot).
A2–A5 добавляются в последующих коммитах.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch

# repo root is parent of "scripts/"
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.snan.patterns import (  # noqa: E402
    PATTERNS,
    hamming_distance,
    pairwise_overlap,
    pattern_density,
    to_input_vector,
)


RESULTS_DIR = REPO_ROOT / "results" / "etap_8_recon"
RESULTS_JSON = REPO_ROOT / "results" / "etap_8_recon.json"

OVERLAP_THRESHOLD = 0.50
MIN_HAMMING_DISTANCE = 12

# Pass-критерии A2/A4.
A2_RECALL_CORR_THRESHOLD = 0.5


def _set_gamma(net, value: float) -> None:
    """Безопасно установить γ астроцитов независимо от типа атрибута.

    В текущей реализации astrocyte.AstrocyteLayer хранит gamma как Python
    float (`self.gamma = gamma` в __init__). Защитная проверка на
    torch.Tensor оставлена на случай, если в будущем gamma переведут в
    register_buffer (например, ради .to(device) совместимости).
    """
    gamma_attr = net.astrocytes.gamma
    if isinstance(gamma_attr, torch.Tensor):
        net.astrocytes.gamma.fill_(value)
    else:
        net.astrocytes.gamma = float(value)
    assert float(net.astrocytes.gamma) == float(value)


def _correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    """Pearson correlation между двумя 1D-тензорами."""
    a = a - a.mean()
    b = b - b.mean()
    denom = (a.norm() * b.norm()).item()
    if denom < 1e-12:
        return 0.0
    return float((a * b).sum().item() / denom)


def _poisson_step(
    input_vec: torch.Tensor,
    rate_hz: float,
    dt_ms: float,
    rng: torch.Generator,
) -> torch.Tensor:
    """Один шаг Poisson-генератора входных спайков (моно-rate, legacy).

    spike_prob[i] = rate_hz * dt_ms * 1e-3 * input_vec[i]
    """
    prob = input_vec * (rate_hz * dt_ms * 1e-3)
    return (torch.rand(input_vec.shape[0], generator=rng) < prob).float()


def _poisson_step_dual(
    input_vec: torch.Tensor,
    active_rate_hz: float,
    inactive_rate_hz: float,
    dt_ms: float,
    rng: torch.Generator,
) -> torch.Tensor:
    """Один шаг Poisson-генератора с разными rates для active/inactive пикселей.

    Используется в A2/A4 после методологической ревизии 13.05.2026
    (см. A2_methodology_revision в results JSON):
        active pixel (input_vec[i] = 1) → active_rate_hz
        inactive pixel (input_vec[i] = 0) → inactive_rate_hz (noise floor)
    """
    rate_per_neuron = (
        input_vec * active_rate_hz + (1.0 - input_vec) * inactive_rate_hz
    )
    prob = rate_per_neuron * (dt_ms * 1e-3)
    return (torch.rand(input_vec.shape[0], generator=rng) < prob).float()


def _classify_histogram(
    w: torch.Tensor, w_min: float, w_max: float
) -> tuple[str, dict[str, float]]:
    """Классификация формы гистограммы w_base после pretrain.

    Возвращает (class_name, stats) где stats содержит fraction_low/mid/high
    относительно равных третей диапазона [w_min, w_max].
    """
    third = (w_max - w_min) / 3
    low_cut = w_min + third
    high_cut = w_max - third
    frac_low = float((w < low_cut).float().mean().item())
    frac_high = float((w >= high_cut).float().mean().item())
    frac_mid = float(((w >= low_cut) & (w < high_cut)).float().mean().item())

    if frac_low + frac_high > 0.6 and frac_mid < 0.3:
        cls = "bimodal"
    elif frac_high > 0.6:
        cls = "unimodal_high"
    elif frac_low > 0.6:
        cls = "unimodal_low"
    else:
        cls = "unimodal_near_initial"

    return cls, {
        "fraction_low": frac_low,
        "fraction_mid": frac_mid,
        "fraction_high": frac_high,
    }


def _load_results() -> dict[str, Any]:
    if RESULTS_JSON.exists():
        return json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    return {}


def _save_results(data: dict[str, Any]) -> None:
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_a1() -> dict[str, Any]:
    """A1 — анализ паттернов как битовых карт.

    Returns
    -------
    dict
        Сводка с density, max_pairwise_overlap, min_hamming_distance,
        worst_pair, all_pass.
    """
    names = list(PATTERNS.keys())
    density = {name: pattern_density(PATTERNS[name]) for name in names}

    overlaps: dict[tuple[str, str], float] = {}
    hammings: dict[tuple[str, str], int] = {}
    for a, b in itertools.combinations(names, 2):
        overlaps[(a, b)] = pairwise_overlap(PATTERNS[a], PATTERNS[b])
        hammings[(a, b)] = hamming_distance(PATTERNS[a], PATTERNS[b])

    max_pair = max(overlaps.items(), key=lambda kv: kv[1])
    min_pair = min(hammings.items(), key=lambda kv: kv[1])

    all_pass = (
        max_pair[1] < OVERLAP_THRESHOLD
        and min_pair[1] >= MIN_HAMMING_DISTANCE
    )

    summary = {
        "density": {n: round(density[n], 4) for n in names},
        "max_pairwise_overlap": round(max_pair[1], 4),
        "max_overlap_pair": list(max_pair[0]),
        "min_hamming_distance": int(min_pair[1]),
        "min_hamming_pair": list(min_pair[0]),
        "worst_pair": list(max_pair[0]),  # legacy name (TASK §3.2)
        "mean_pairwise_overlap": round(
            float(np.mean(list(overlaps.values()))), 4
        ),
        "mean_hamming_distance": round(
            float(np.mean(list(hammings.values()))), 4
        ),
        "all_pass": bool(all_pass),
        "overlap_threshold": OVERLAP_THRESHOLD,
        "min_hamming_threshold": MIN_HAMMING_DISTANCE,
    }

    # Plot — 10 субплотов 8x8.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5.5))
    for ax, name in zip(axes.flat, names):
        ax.imshow(PATTERNS[name], cmap="Greys", vmin=0, vmax=1)
        ax.set_title(f"{name}  d={density[name]:.2f}")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(
        f"A1: 10 hand-coded 8x8 patterns  "
        f"(max overlap={max_pair[1]:.2f} on {max_pair[0]}, "
        f"min Hamming={min_pair[1]} on {min_pair[0]})"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A1_patterns.png", dpi=120)
    plt.close(fig)

    # Дополнительный plot — heatmaps overlap и Hamming для отчёта.
    n = len(names)
    ov_mat = np.zeros((n, n))
    ha_mat = np.zeros((n, n), dtype=int)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i == j:
                ov_mat[i, j] = 1.0
                ha_mat[i, j] = 0
            elif i < j:
                ov_mat[i, j] = overlaps[(a, b)]
                ov_mat[j, i] = overlaps[(a, b)]
                ha_mat[i, j] = hammings[(a, b)]
                ha_mat[j, i] = hammings[(a, b)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    im1 = ax1.imshow(ov_mat, cmap="Reds", vmin=0, vmax=1)
    ax1.set_title("pairwise overlap (IoU)")
    ax1.set_xticks(range(n)); ax1.set_xticklabels(names)
    ax1.set_yticks(range(n)); ax1.set_yticklabels(names)
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    for i in range(n):
        for j in range(n):
            ax1.text(j, i, f"{ov_mat[i, j]:.2f}", ha="center", va="center",
                     fontsize=8, color="black")

    im2 = ax2.imshow(ha_mat, cmap="Greens", vmin=0, vmax=64)
    ax2.set_title("pairwise Hamming distance")
    ax2.set_xticks(range(n)); ax2.set_xticklabels(names)
    ax2.set_yticks(range(n)); ax2.set_yticklabels(names)
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    for i in range(n):
        for j in range(n):
            ax2.text(j, i, f"{ha_mat[i, j]}", ha="center", va="center",
                     fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A1_overlap_hamming.png", dpi=120)
    plt.close(fig)

    return summary


A2_METHODOLOGY_REVISION = {
    "date": "2026-05-13",
    "trigger": "A2 v1 failed: 0 exc / 0 inh spikes за 30 000 шагов",
    "failed_commit": "4646824",
    "old_spec_section": "TASK_etap_8_recon.md §B.1 (active=50 Гц, inactive=0 Гц)",
    "new_spec": {
        "active_pixel_rate_hz": 80.0,
        "inactive_pixel_rate_hz": 10.0,
        "inter_presentation_silence_rate_hz": 0.0,
    },
    "reason": (
        "Чистая §B.1 (active=50 Hz, inactive=0 Hz) даёт total input rate "
        "≈ 750 Гц для pattern K (density 23%) — недостаточно, чтобы "
        "преодолеть feed-forward inhibition (input→inh w=2.0, "
        "inh→exc w=2.5). Сеть остаётся под порогом ∀t. Ревизия "
        "поднимает active до 80 Hz и добавляет noise floor 10 Hz на "
        "неактивные входы — аналогично canonical baseline "
        "(experiments/acm_vs_snn.py:generate_switching_input). "
        "Silence (между предъявлениями) остаётся 0 Hz на всех входах — "
        "сохраняет смысл 'silence' для затухания трасс STDP."
    ),
    "noise_floor_vs_salt_and_pepper": (
        "noise floor 10 Hz — фоновый драйв на пикселях, которые в "
        "битмапе = 0. Salt-and-pepper noise (для testing) — битовая "
        "порча самой битмапы (флип пикселей 0↔1) ДО конвертации в "
        "Poisson rates. Это разные механизмы и применяются вместе: "
        "сначала s&p флипает биты, затем active=80 / inactive=10 Hz "
        "конвертирует получившуюся (зашумлённую) битмапу в Poisson."
    ),
    "sanity_check_required": (
        "Перед полным A2 — sanity check (run_a2_sanity): 500 мс γ=0, "
        "STDP off, замер mean exc firing rate. Pass: 5–25 Гц. "
        "Out-of-range → стоп для калибровки."
    ),
}


def run_a2_sanity(
    seed: int = 42,
    pattern_name: str = "K",
    duration_ms: float = 500.0,
    active_rate_hz: float = 80.0,
    inactive_rate_hz: float = 10.0,
) -> dict[str, Any]:
    """Q1 sanity-check перед полным A2.

    Прогон ``duration_ms`` мс паттерна на новых rates, γ=0, STDP off.
    Замер mean firing rate exc-нейронов. Pass-диапазон [5, 25] Гц.
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg_path = REPO_ROOT / "configs" / "baseline.yaml"
    cfg = load_config(cfg_path)
    dt = cfg["simulation"]["dt"]

    torch.manual_seed(seed)
    net = ACMSNNNetwork(config=cfg)
    _set_gamma(net, 0.0)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    n_steps = int(round(duration_ms / dt))
    input_vec = to_input_vector(PATTERNS[pattern_name])

    rng = torch.Generator()
    rng.manual_seed(seed)

    total_input = 0
    total_exc = 0
    total_inh = 0
    bin_steps = int(round(10.0 / dt))
    diag_input: list[int] = []
    diag_exc: list[int] = []
    diag_inh: list[int] = []
    bin_i = bin_e = bin_h = 0
    bin_count = 0

    for s in range(n_steps):
        spikes_in = _poisson_step_dual(
            input_vec, active_rate_hz, inactive_rate_hz, dt, rng
        )
        result = net.step(spikes_in, learn=True)
        n_in = int(spikes_in.sum().item())
        n_e = int(result["exc_spikes"].sum().item())
        n_i = int(result["inh_spikes"].sum().item())
        total_input += n_in
        total_exc += n_e
        total_inh += n_i
        bin_i += n_in; bin_e += n_e; bin_h += n_i
        bin_count += 1
        if bin_count == bin_steps:
            diag_input.append(bin_i); diag_exc.append(bin_e); diag_inh.append(bin_h)
            bin_i = bin_e = bin_h = 0
            bin_count = 0
    if bin_count > 0:
        diag_input.append(bin_i); diag_exc.append(bin_e); diag_inh.append(bin_h)

    duration_s = duration_ms / 1000.0
    mean_exc_hz = total_exc / (net.n_exc * duration_s)
    mean_inh_hz = total_inh / (net.n_inh * duration_s)
    mean_input_hz = total_input / (net.n_input * duration_s)

    pass_low, pass_high = 5.0, 25.0
    if mean_exc_hz < pass_low:
        verdict = "underdrive"
        recommendation = "raise active to 100 Hz"
    elif mean_exc_hz > 40.0:
        verdict = "overdrive"
        recommendation = "lower active to 60 Hz"
    elif mean_exc_hz <= pass_high:
        verdict = "in_range"
        recommendation = "proceed to full A2"
    else:  # 25 < mean_exc_hz <= 40
        verdict = "high_but_acceptable"
        recommendation = "borderline — check with student"

    in_range = pass_low <= mean_exc_hz <= pass_high

    # Restore state.
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(True)

    # Plot.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(11, 4.5))
    t_ms = np.arange(len(diag_input)) * 10.0
    ax.plot(t_ms, diag_input, label="input/10ms", color="gray", lw=0.7)
    ax.plot(t_ms, diag_exc, label="exc/10ms", color="indianred", lw=1.0)
    ax.plot(t_ms, diag_inh, label="inh/10ms", color="steelblue", lw=1.0)
    ax.set_title(
        f"A2 sanity: pattern={pattern_name}, "
        f"active={active_rate_hz:.0f}Гц, inactive={inactive_rate_hz:.0f}Гц, "
        f"γ=0, STDP off. mean exc={mean_exc_hz:.2f} Hz "
        f"({'IN RANGE' if in_range else 'OUT OF RANGE'} [5,25])"
    )
    ax.set_xlabel("t, ms"); ax.set_ylabel("spikes per 10 ms")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A2_sanity.png", dpi=120)
    plt.close(fig)

    return {
        "pattern": pattern_name,
        "seed": seed,
        "duration_ms": duration_ms,
        "active_rate_hz": active_rate_hz,
        "inactive_rate_hz": inactive_rate_hz,
        "gamma": 0.0,
        "stdp_enabled": False,
        "n_input_spikes_total": total_input,
        "n_exc_spikes_total": total_exc,
        "n_inh_spikes_total": total_inh,
        "mean_input_firing_rate_hz": round(mean_input_hz, 4),
        "mean_exc_firing_rate_hz": round(mean_exc_hz, 4),
        "mean_inh_firing_rate_hz": round(mean_inh_hz, 4),
        "pass_range_hz": [pass_low, pass_high],
        "in_range": in_range,
        "verdict": verdict,
        "recommendation": recommendation,
    }


def _warm_up_network(
    net,
    duration_ms: float,
    dt: float,
    rate_hz_all: float,
    rng: torch.Generator,
) -> None:
    """Warm-up прогон с нейтральным входом перед замером.

    Все ``n_input`` нейронов получают одинаковый Poisson rate (10 Гц по
    R.1.1). STDP должен быть заморожен ВНЕ функции (мы не трогаем флаг,
    чтобы вызывающий код управлял этим явно).
    """
    n_steps = int(round(duration_ms / dt))
    rate_vec = torch.full((net.n_input,), 1.0)  # все «активны» (но при
    # передаче в _poisson_step_dual нужно различать active/inactive).
    # Проще: явный Poisson на ровный 10 Гц через _poisson_step.
    prob = rate_hz_all * dt * 1e-3
    for _ in range(n_steps):
        spikes_in = (torch.rand(net.n_input, generator=rng) < prob).float()
        net.step(spikes_in, learn=True)  # learn=True OK (dw=0 если флаг)


def run_a25_q1_sanity_576(
    seed: int = 42,
    pattern_name: str = "K",
    duration_ms: float = 500.0,
    active_rate_hz: float = 80.0,
    inactive_rate_hz: float = 10.0,
    warm_up_ms: float = 500.0,
    warm_up_rate_hz: float = 10.0,
    config_path: str = "configs/snan_recon_576.yaml",
) -> dict[str, Any]:
    """R.1.2 — sanity на n_exc=576.

    Протокол:
    1. Создать сеть из snan_recon_576.yaml (n_exc=576, n_astro=36).
    2. γ=0, STDP frozen.
    3. Warm-up 500 мс на нейтральном входе (10 Гц на всех 64).
    4. Замер: 500 мс паттерна K (active=80, inactive=10), считать
       mean exc firing rate за полные 500 мс (без отброса первых ms,
       т.к. warm-up уже стабилизировал состояние).

    Pass-диапазон: mean_exc_firing_rate ∈ [5, 25] Гц.
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg_path = REPO_ROOT / config_path
    cfg = load_config(cfg_path)
    dt = cfg["simulation"]["dt"]

    torch.manual_seed(seed)
    net = ACMSNNNetwork(config=cfg)
    _set_gamma(net, 0.0)
    net.stdp_ee.set_learning_enabled(False)
    net.reset()

    assert net.n_exc == 576, f"expected n_exc=576, got {net.n_exc}"
    assert net.astrocytes.n_astrocytes == 36, (
        f"expected n_astro=36, got {net.astrocytes.n_astrocytes}"
    )

    n_steps = int(round(duration_ms / dt))
    input_vec = to_input_vector(PATTERNS[pattern_name])

    # Warm-up (отдельный RNG, чтобы не контаминировать измерение).
    warm_rng = torch.Generator(); warm_rng.manual_seed(seed)
    _warm_up_network(net, warm_up_ms, dt, warm_up_rate_hz, warm_rng)

    # Замер.
    rng = torch.Generator(); rng.manual_seed(seed + 100)
    total_input = total_exc = total_inh = 0
    bin_steps = int(round(10.0 / dt))
    diag_input: list[int] = []
    diag_exc: list[int] = []
    diag_inh: list[int] = []
    bin_i = bin_e = bin_h = 0
    bin_count = 0
    for s in range(n_steps):
        spikes_in = _poisson_step_dual(
            input_vec, active_rate_hz, inactive_rate_hz, dt, rng
        )
        result = net.step(spikes_in, learn=True)
        n_in = int(spikes_in.sum().item())
        n_e = int(result["exc_spikes"].sum().item())
        n_i = int(result["inh_spikes"].sum().item())
        total_input += n_in; total_exc += n_e; total_inh += n_i
        bin_i += n_in; bin_e += n_e; bin_h += n_i
        bin_count += 1
        if bin_count == bin_steps:
            diag_input.append(bin_i); diag_exc.append(bin_e); diag_inh.append(bin_h)
            bin_i = bin_e = bin_h = 0
            bin_count = 0
    if bin_count > 0:
        diag_input.append(bin_i); diag_exc.append(bin_e); diag_inh.append(bin_h)

    duration_s = duration_ms / 1000.0
    mean_exc_hz = total_exc / (net.n_exc * duration_s)
    mean_inh_hz = total_inh / (net.n_inh * duration_s)
    mean_input_hz = total_input / (net.n_input * duration_s)

    pass_low, pass_high = 5.0, 25.0
    in_range = pass_low <= mean_exc_hz <= pass_high

    if mean_exc_hz < pass_low:
        verdict = "underdrive"
        recommendation = "raise active_rate_hz to 100 или 120 на 576"
        active_rate_used = None  # ждать решения студента
    elif mean_exc_hz > pass_high:
        verdict = "overdrive"
        recommendation = "lower active_rate_hz to 60 или 50 на 576"
        active_rate_used = None
    else:
        verdict = "in_range"
        recommendation = "fix active_rate_hz=80 для обоих размеров, идти в S0/S1/S2"
        active_rate_used = 80

    # Restore state.
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(True)

    # Plot.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 1, figsize=(11, 4.5))
    t_ms = np.arange(len(diag_input)) * 10.0
    ax.plot(t_ms, diag_input, label="input/10ms", color="gray", lw=0.7)
    ax.plot(t_ms, diag_exc, label="exc/10ms", color="indianred", lw=1.0)
    ax.plot(t_ms, diag_inh, label="inh/10ms", color="steelblue", lw=1.0)
    ax.set_title(
        f"A25 Q1 sanity (n_exc=576): pattern={pattern_name}, "
        f"warm-up {warm_up_ms:.0f}ms @ {warm_up_rate_hz:.0f}Hz then "
        f"{duration_ms:.0f}ms @ active={active_rate_hz:.0f}/"
        f"inactive={inactive_rate_hz:.0f}Hz. "
        f"mean exc = {mean_exc_hz:.2f} Гц "
        f"({'IN RANGE' if in_range else 'OUT OF RANGE'} [5,25])"
    )
    ax.set_xlabel("t, ms (после warm-up)")
    ax.set_ylabel("spikes per 10 ms (whole population)")
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A25_Q1_sanity_576.png", dpi=120)
    plt.close(fig)

    return {
        "size_n_exc": net.n_exc,
        "size_n_inh": net.n_inh,
        "size_n_astrocytes": net.astrocytes.n_astrocytes,
        "config_path": config_path,
        "pattern": pattern_name,
        "seed": seed,
        "warm_up_ms": warm_up_ms,
        "warm_up_rate_hz_all": warm_up_rate_hz,
        "duration_ms": duration_ms,
        "active_rate_hz": active_rate_hz,
        "inactive_rate_hz": inactive_rate_hz,
        "gamma": 0.0,
        "stdp_enabled": False,
        "n_input_spikes_total": total_input,
        "n_exc_spikes_total": total_exc,
        "n_inh_spikes_total": total_inh,
        "mean_input_firing_rate_hz": round(mean_input_hz, 4),
        "mean_exc_firing_rate_hz": round(mean_exc_hz, 4),
        "mean_inh_firing_rate_hz": round(mean_inh_hz, 4),
        "in_range_5_25": in_range,
        "verdict": verdict,
        "recommendation": recommendation,
        "active_rate_used_for_576": active_rate_used,
        "active_rate_used_for_256": 80,
    }


# =========================================================================
# A2.5 separability sweep — P.3 (PATCH_P3_final.md §R.1–R.4)
# =========================================================================


def _measure_imprint_recall(
    net,
    dt: float,
    pattern_names: list[str],
    active_rate_hz: float,
    inactive_rate_hz: float,
    presentation_ms: float,
    warm_up_ms: float,
    warm_up_rate_hz: float,
    pause_ms: float,
    window_ms: tuple[float, float],
    base_seed: int,
) -> dict[str, dict[str, torch.Tensor | float | int]]:
    """Замер imprint и recall для каждого паттерна (R.1.1 протокол).

    Для каждого паттерна последовательно:
      1. warm-up ``warm_up_ms`` (Poisson rate_hz_all на ВСЕХ входах)
      2. презентация ``presentation_ms`` (active/inactive rates),
         накапливать exc spikes в окне [window_ms[0], window_ms[1]] →
         **imprint**
      3. пауза ``pause_ms`` (0 Гц на всех)
      4. warm-up ``warm_up_ms``
      5. презентация ``presentation_ms`` с ДРУГИМ Poisson seed → **recall**
      6. пауза ``pause_ms``

    STDP заморозить ВНЕ функции, если требуется.

    Returns
    -------
    dict[pattern] -> {
        "imprint": tensor(n_exc)   — Hz, mean firing rate в окне imprint,
        "recall":  tensor(n_exc)   — Hz, mean firing rate в окне recall,
        "imprint_total_input": int,
        "imprint_total_exc":   int,
        "recall_total_input":  int,
        "recall_total_exc":    int,
    }
    """
    presentation_steps = int(round(presentation_ms / dt))
    warm_up_steps = int(round(warm_up_ms / dt))
    pause_steps = int(round(pause_ms / dt))
    w0 = int(round(window_ms[0] / dt))
    w1 = int(round(window_ms[1] / dt))
    window_s = (window_ms[1] - window_ms[0]) / 1000.0
    warm_prob = warm_up_rate_hz * dt * 1e-3
    zero_in = torch.zeros(net.n_input)

    out: dict[str, dict] = {}
    for pidx, name in enumerate(pattern_names):
        input_vec = to_input_vector(PATTERNS[name])

        # === imprint ===
        warm_rng = torch.Generator()
        warm_rng.manual_seed(base_seed + 1000 * pidx)
        for _ in range(warm_up_steps):
            spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
            net.step(spk, learn=True)

        imp_rng = torch.Generator()
        imp_rng.manual_seed(base_seed + 1000 * pidx + 1)
        imp_accum = torch.zeros(net.n_exc)
        imp_input = imp_exc = 0
        for s in range(presentation_steps):
            spk = _poisson_step_dual(
                input_vec, active_rate_hz, inactive_rate_hz, dt, imp_rng
            )
            res = net.step(spk, learn=True)
            imp_input += int(spk.sum().item())
            imp_exc += int(res["exc_spikes"].sum().item())
            if w0 <= s < w1:
                imp_accum += res["exc_spikes"]
        imprint = imp_accum / window_s  # Hz

        for _ in range(pause_steps):
            net.step(zero_in, learn=True)

        # === recall (ДРУГОЙ Poisson seed для того же паттерна) ===
        warm_rng = torch.Generator()
        warm_rng.manual_seed(base_seed + 1000 * pidx + 500)
        for _ in range(warm_up_steps):
            spk = (torch.rand(net.n_input, generator=warm_rng) < warm_prob).float()
            net.step(spk, learn=True)

        rec_rng = torch.Generator()
        rec_rng.manual_seed(base_seed + 1000 * pidx + 501)
        rec_accum = torch.zeros(net.n_exc)
        rec_input = rec_exc = 0
        for s in range(presentation_steps):
            spk = _poisson_step_dual(
                input_vec, active_rate_hz, inactive_rate_hz, dt, rec_rng
            )
            res = net.step(spk, learn=True)
            rec_input += int(spk.sum().item())
            rec_exc += int(res["exc_spikes"].sum().item())
            if w0 <= s < w1:
                rec_accum += res["exc_spikes"]
        recall = rec_accum / window_s

        for _ in range(pause_steps):
            net.step(zero_in, learn=True)

        out[name] = {
            "imprint": imprint,
            "recall": recall,
            "imprint_total_input": imp_input,
            "imprint_total_exc": imp_exc,
            "recall_total_input": rec_input,
            "recall_total_exc": rec_exc,
        }
    return out


def _pretrain_phase(
    net,
    dt: float,
    pattern_names: list[str],
    n_reps_per_pattern: int,
    presentation_ms: float,
    silence_ms: float,
    active_rate_hz: float,
    inactive_rate_hz: float,
    shuffle_seed: int,
    poisson_seed: int,
) -> dict[str, Any]:
    """Pretrain (γ=0, STDP on). Возвращает spike-budget + w_base snapshot.

    Случайный порядок предъявлений: ровно ``n_reps_per_pattern`` штук
    каждого паттерна, перемешать с фиксированным seed.
    Inter-presentation pause: ``silence_ms`` (0 Гц на всех входах).
    """
    import random

    presentation_steps = int(round(presentation_ms / dt))
    silence_steps = int(round(silence_ms / dt))
    zero_in = torch.zeros(net.n_input)

    # Порядок.
    order: list[str] = []
    for name in pattern_names:
        order.extend([name] * n_reps_per_pattern)
    rnd = random.Random(shuffle_seed)
    rnd.shuffle(order)

    rng = torch.Generator(); rng.manual_seed(poisson_seed)

    total_input = total_exc = total_inh = 0
    pretrain_steps_total = 0

    for name in order:
        input_vec = to_input_vector(PATTERNS[name])
        for _ in range(presentation_steps):
            spk = _poisson_step_dual(
                input_vec, active_rate_hz, inactive_rate_hz, dt, rng
            )
            res = net.step(spk, learn=True)
            total_input += int(spk.sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            total_inh += int(res["inh_spikes"].sum().item())
            pretrain_steps_total += 1
        for _ in range(silence_steps):
            res = net.step(zero_in, learn=True)
            total_inh += int(res["inh_spikes"].sum().item())
            total_exc += int(res["exc_spikes"].sum().item())
            pretrain_steps_total += 1

    pretrain_duration_s = pretrain_steps_total * dt / 1000.0
    mean_exc_rate_hz = total_exc / (net.n_exc * pretrain_duration_s)
    mean_inh_rate_hz = total_inh / (net.n_inh * pretrain_duration_s)

    return {
        "n_presentations": len(order),
        "pretrain_steps_total": pretrain_steps_total,
        "pretrain_duration_ms": pretrain_steps_total * dt,
        "pretrain_duration_s": pretrain_duration_s,
        "total_input_spikes": total_input,
        "total_exc_spikes": total_exc,
        "total_inh_spikes": total_inh,
        "mean_exc_rate_during_pretrain_hz": mean_exc_rate_hz,
        "mean_inh_rate_during_pretrain_hz": mean_inh_rate_hz,
        "order": order,
    }


def _w_base_stats(net) -> dict[str, float]:
    """Stats по активным (mask>0) E→E весам."""
    mask = net.syn_exc_exc.mask
    w = net.syn_exc_exc.w_base[mask > 0].detach()
    w_min = float(net.syn_exc_exc.w_min)
    w_max = float(net.syn_exc_exc.w_max)
    third = (w_max - w_min) / 3
    low_cut = w_min + third
    high_cut = w_max - third
    return {
        "mean": float(w.mean().item()),
        "std": float(w.std().item()),
        "min": float(w.min().item()),
        "max": float(w.max().item()),
        "fraction_low": float((w < low_cut).float().mean().item()),
        "fraction_mid": float(((w >= low_cut) & (w < high_cut)).float().mean().item()),
        "fraction_high": float((w >= high_cut).float().mean().item()),
        "n_active_synapses": int(mask.sum().item()),
    }


def _compute_separability(
    measurements: dict[str, dict],
    pattern_names: list[str],
) -> dict[str, float]:
    """Confusion matrix → diag, off, separability.

    diag = mean(corr(recall_p, imprint_p)) для p ∈ patterns
    off  = mean(corr(recall_p, imprint_q)) для p != q
    separability = diag - off
    """
    if len(pattern_names) != 2:
        raise NotImplementedError("Текущая реализация поддерживает ровно 2 паттерна.")
    a, b = pattern_names
    imp_a = measurements[a]["imprint"]; rec_a = measurements[a]["recall"]
    imp_b = measurements[b]["imprint"]; rec_b = measurements[b]["recall"]
    corr_aa = _correlation(rec_a, imp_a)
    corr_bb = _correlation(rec_b, imp_b)
    corr_ab = _correlation(rec_a, imp_b)  # recall A vs imprint B
    corr_ba = _correlation(rec_b, imp_a)  # recall B vs imprint A
    diag = (corr_aa + corr_bb) / 2
    off = (corr_ab + corr_ba) / 2
    return {
        f"corr_{a}{a}": round(corr_aa, 4),
        f"corr_{b}{b}": round(corr_bb, 4),
        f"corr_{a}{b}": round(corr_ab, 4),
        f"corr_{b}{a}": round(corr_ba, 4),
        "diag": round(diag, 4),
        "off": round(off, 4),
        "separability": round(diag - off, 4),
    }


def _scenario_block(measurements: dict, pattern_names: list[str],
                    w_after: dict[str, float],
                    w_before: dict[str, float] | None,
                    pretrain_summary: dict | None,
                    wall_time_sec: float) -> dict[str, Any]:
    """Сводный JSON-блок для одного сценария S0/S1/S2."""
    sep = _compute_separability(measurements, pattern_names)
    a, b = pattern_names
    block = {
        **sep,
        f"imprint_{a}_mean_hz": round(
            float(measurements[a]["imprint"].mean().item()), 4),
        f"imprint_{b}_mean_hz": round(
            float(measurements[b]["imprint"].mean().item()), 4),
        f"imprint_{a}_sparsity_above_1Hz": round(
            float((measurements[a]["imprint"] > 1.0).float().mean().item()), 4),
        f"imprint_{b}_sparsity_above_1Hz": round(
            float((measurements[b]["imprint"] > 1.0).float().mean().item()), 4),
        f"recall_{a}_mean_hz": round(
            float(measurements[a]["recall"].mean().item()), 4),
        f"recall_{b}_mean_hz": round(
            float(measurements[b]["recall"].mean().item()), 4),
        "w_base_after_mean": round(w_after["mean"], 6),
        "w_base_after_std": round(w_after["std"], 6),
        "w_base_after_min": round(w_after["min"], 6),
        "w_base_after_max": round(w_after["max"], 6),
        "fraction_low_after": round(w_after["fraction_low"], 4),
        "fraction_mid_after": round(w_after["fraction_mid"], 4),
        "fraction_high_after": round(w_after["fraction_high"], 4),
        "wall_time_sec": round(wall_time_sec, 2),
    }
    if w_before is not None:
        block["delta_w_base_mean"] = round(
            w_after["mean"] - w_before["mean"], 8)
        block["delta_w_base_std"] = round(w_after["std"] - w_before["std"], 8)
    if pretrain_summary is not None:
        block["pretrain_n_presentations"] = pretrain_summary["n_presentations"]
        block["pretrain_duration_s"] = round(
            pretrain_summary["pretrain_duration_s"], 4)
        block["pretrain_total_exc_spikes"] = pretrain_summary["total_exc_spikes"]
        block["pretrain_total_inh_spikes"] = pretrain_summary["total_inh_spikes"]
        block["pretrain_total_input_spikes"] = pretrain_summary[
            "total_input_spikes"]
        block["pretrain_mean_exc_rate_hz"] = round(
            pretrain_summary["mean_exc_rate_during_pretrain_hz"], 4)
        block["pretrain_mean_inh_rate_hz"] = round(
            pretrain_summary["mean_inh_rate_during_pretrain_hz"], 4)
    return block


def run_a25_sweep(
    config_path: str,
    label: str,
    pattern_names: tuple[str, ...] = ("K", "A"),
    seed: int = 42,
    active_rate_hz: float = 80.0,
    inactive_rate_hz: float = 10.0,
    presentation_ms: float = 200.0,
    silence_ms: float = 50.0,
    warm_up_ms: float = 500.0,
    warm_up_rate_hz: float = 10.0,
    pause_ms: float = 500.0,
    window_ms: tuple[float, float] = (50.0, 200.0),
    s1_reps_per_pattern: int = 50,
    s2_reps_per_pattern: int = 150,
) -> dict[str, Any]:
    """A2.5 separability sweep — S0/S1/S2 на одной сетке.

    label — для логов и plots, например "256" или "576".
    """
    import time
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg_path = REPO_ROOT / config_path
    cfg = load_config(cfg_path)
    dt = cfg["simulation"]["dt"]
    plist = list(pattern_names)

    def _make_net() -> Any:
        torch.manual_seed(seed)
        n = ACMSNNNetwork(config=cfg)
        _set_gamma(n, 0.0)
        n.reset()
        return n

    sweep_results: dict[str, Any] = {}

    # ---------------- S0: no pretrain ----------------
    print(f"[A25/{label}] S0_no_pretrain — start", file=sys.stderr)
    t0 = time.perf_counter()
    net = _make_net()
    net.stdp_ee.set_learning_enabled(False)  # никакого обучения
    w_before_s0 = _w_base_stats(net)
    meas_s0 = _measure_imprint_recall(
        net, dt, plist, active_rate_hz, inactive_rate_hz,
        presentation_ms, warm_up_ms, warm_up_rate_hz, pause_ms,
        window_ms, base_seed=seed + 10_000,
    )
    w_after_s0 = _w_base_stats(net)
    wt_s0 = time.perf_counter() - t0
    sweep_results["S0_no_pretrain"] = _scenario_block(
        meas_s0, plist, w_after_s0, w_before=None,
        pretrain_summary=None, wall_time_sec=wt_s0,
    )
    print(
        f"[A25/{label}] S0 done in {wt_s0:.1f}s — "
        f"sep={sweep_results['S0_no_pretrain']['separability']:.4f}",
        file=sys.stderr,
    )

    # ---------------- S1: pretrain 10 sec per pattern ----------------
    print(f"[A25/{label}] S1_pretrain_10s — start", file=sys.stderr)
    t1 = time.perf_counter()
    net = _make_net()
    net.stdp_ee.set_learning_enabled(True)
    w_before_s1 = _w_base_stats(net)
    pretrain_s1 = _pretrain_phase(
        net, dt, plist,
        n_reps_per_pattern=s1_reps_per_pattern,
        presentation_ms=presentation_ms, silence_ms=silence_ms,
        active_rate_hz=active_rate_hz, inactive_rate_hz=inactive_rate_hz,
        shuffle_seed=seed, poisson_seed=seed + 1,
    )
    net.stdp_ee.set_learning_enabled(False)
    meas_s1 = _measure_imprint_recall(
        net, dt, plist, active_rate_hz, inactive_rate_hz,
        presentation_ms, warm_up_ms, warm_up_rate_hz, pause_ms,
        window_ms, base_seed=seed + 20_000,
    )
    w_after_s1 = _w_base_stats(net)
    wt_s1 = time.perf_counter() - t1
    sweep_results["S1_pretrain_10s"] = _scenario_block(
        meas_s1, plist, w_after_s1, w_before=w_before_s1,
        pretrain_summary=pretrain_s1, wall_time_sec=wt_s1,
    )
    print(
        f"[A25/{label}] S1 done in {wt_s1:.1f}s — "
        f"sep={sweep_results['S1_pretrain_10s']['separability']:.4f}, "
        f"delta_w_mean={sweep_results['S1_pretrain_10s']['delta_w_base_mean']:.2e}",
        file=sys.stderr,
    )

    # ---------------- S2: pretrain 30 sec per pattern ----------------
    print(f"[A25/{label}] S2_pretrain_30s — start", file=sys.stderr)
    t2 = time.perf_counter()
    net = _make_net()
    net.stdp_ee.set_learning_enabled(True)
    w_before_s2 = _w_base_stats(net)
    pretrain_s2 = _pretrain_phase(
        net, dt, plist,
        n_reps_per_pattern=s2_reps_per_pattern,
        presentation_ms=presentation_ms, silence_ms=silence_ms,
        active_rate_hz=active_rate_hz, inactive_rate_hz=inactive_rate_hz,
        shuffle_seed=seed, poisson_seed=seed + 1,
    )
    net.stdp_ee.set_learning_enabled(False)
    meas_s2 = _measure_imprint_recall(
        net, dt, plist, active_rate_hz, inactive_rate_hz,
        presentation_ms, warm_up_ms, warm_up_rate_hz, pause_ms,
        window_ms, base_seed=seed + 30_000,
    )
    w_after_s2 = _w_base_stats(net)
    wt_s2 = time.perf_counter() - t2
    sweep_results["S2_pretrain_30s"] = _scenario_block(
        meas_s2, plist, w_after_s2, w_before=w_before_s2,
        pretrain_summary=pretrain_s2, wall_time_sec=wt_s2,
    )
    print(
        f"[A25/{label}] S2 done in {wt_s2:.1f}s — "
        f"sep={sweep_results['S2_pretrain_30s']['separability']:.4f}, "
        f"delta_w_mean={sweep_results['S2_pretrain_30s']['delta_w_base_mean']:.2e}",
        file=sys.stderr,
    )

    # Сохранить w_base тензоры (после S2) для возможной пост-обработки.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        net.syn_exc_exc.w_base.detach().cpu(),
        RESULTS_DIR / f"A25_w_base_after_S2_{label}.pt",
    )

    # === Plot для этого размера ===
    a, b = plist
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ax_a, ax_b, ax_c = axes

    # (a) separability vs pretrain duration (linear x на 0/10/30 сек)
    durations = [0.0, 10.0, 30.0]
    sep_vals = [
        sweep_results["S0_no_pretrain"]["separability"],
        sweep_results["S1_pretrain_10s"]["separability"],
        sweep_results["S2_pretrain_30s"]["separability"],
    ]
    diag_vals = [
        sweep_results["S0_no_pretrain"]["diag"],
        sweep_results["S1_pretrain_10s"]["diag"],
        sweep_results["S2_pretrain_30s"]["diag"],
    ]
    off_vals = [
        sweep_results["S0_no_pretrain"]["off"],
        sweep_results["S1_pretrain_10s"]["off"],
        sweep_results["S2_pretrain_30s"]["off"],
    ]
    ax_a.plot(durations, sep_vals, "o-", label="separability",
              color="darkgreen", lw=2, ms=8)
    ax_a.plot(durations, diag_vals, "s--", label="diag (mean corr_KK,AA)",
              color="steelblue", alpha=0.7)
    ax_a.plot(durations, off_vals, "v--", label="off (mean corr_KA,AK)",
              color="indianred", alpha=0.7)
    ax_a.set_xlabel("pretrain duration per pattern, sec")
    ax_a.set_ylabel("correlation / separability")
    ax_a.set_title(f"(a) separability vs pretrain  [n_exc={label}]")
    ax_a.legend(loc="lower right", fontsize=9)
    ax_a.grid(alpha=0.3)

    # (b) гистограммы w_base после S0/S1/S2.
    s0_w = w_after_s0
    s1_w = w_after_s1
    s2_w = w_after_s2
    # Перепрочитаем активные веса из тензоров (через _w_base_stats они
    # уже стерты — нужно их сохранить заранее).
    # В нашем случае w_base после S2 = текущий net.syn_exc_exc.w_base.
    # Для S0 и S1 нужны были бы snapshots; берём w_base после S2 как
    # репрезентатив самого "обученного" состояния, плюс w_before как
    # baseline для контекста.
    # Это упрощение: точные гистограммы S0/S1/S2 строятся через текстовые
    # фракции (см. ниже).
    bar_labels = ["fraction_low", "fraction_mid", "fraction_high"]
    s0_fracs = [
        sweep_results["S0_no_pretrain"]["fraction_low_after"],
        sweep_results["S0_no_pretrain"]["fraction_mid_after"],
        sweep_results["S0_no_pretrain"]["fraction_high_after"],
    ]
    s1_fracs = [
        sweep_results["S1_pretrain_10s"]["fraction_low_after"],
        sweep_results["S1_pretrain_10s"]["fraction_mid_after"],
        sweep_results["S1_pretrain_10s"]["fraction_high_after"],
    ]
    s2_fracs = [
        sweep_results["S2_pretrain_30s"]["fraction_low_after"],
        sweep_results["S2_pretrain_30s"]["fraction_mid_after"],
        sweep_results["S2_pretrain_30s"]["fraction_high_after"],
    ]
    x_pos = np.arange(len(bar_labels))
    width = 0.27
    ax_b.bar(x_pos - width, s0_fracs, width, label="S0", color="lightgray",
             edgecolor="black")
    ax_b.bar(x_pos, s1_fracs, width, label="S1 (10s)",
             color="steelblue", edgecolor="black")
    ax_b.bar(x_pos + width, s2_fracs, width, label="S2 (30s)",
             color="indianred", edgecolor="black")
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(bar_labels, rotation=0)
    ax_b.set_ylabel("fraction of active E→E synapses")
    ax_b.set_title(f"(b) w_base distribution by scenario [n_exc={label}]")
    ax_b.legend(loc="upper center")
    ax_b.grid(axis="y", alpha=0.3)

    # (c) confusion matrix 2×2 для S2.
    s2 = sweep_results["S2_pretrain_30s"]
    cm = np.array([
        [s2[f"corr_{a}{a}"], s2[f"corr_{a}{b}"]],
        [s2[f"corr_{b}{a}"], s2[f"corr_{b}{b}"]],
    ])
    im = ax_c.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1)
    ax_c.set_xticks([0, 1]); ax_c.set_xticklabels([f"imprint {a}", f"imprint {b}"])
    ax_c.set_yticks([0, 1]); ax_c.set_yticklabels([f"recall {a}", f"recall {b}"])
    for i in range(2):
        for j in range(2):
            ax_c.text(j, i, f"{cm[i, j]:.3f}", ha="center", va="center",
                      color="white" if abs(cm[i, j]) > 0.5 else "black",
                      fontsize=12)
    ax_c.set_title(
        f"(c) confusion matrix S2  [sep={s2['separability']:.3f}]"
    )
    plt.colorbar(im, ax=ax_c, fraction=0.046)

    fig.suptitle(
        f"A2.5 separability sweep, n_exc={label}, patterns={a}/{b}, "
        f"γ=0, active={active_rate_hz:.0f}Hz / inactive={inactive_rate_hz:.0f}Hz"
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / f"A25_separability_{label}.png", dpi=120)
    plt.close(fig)

    return sweep_results


def make_a25_size_comparison_plot(
    size_256: dict[str, Any], size_576: dict[str, Any],
) -> None:
    """Plot A25_size_comparison.png — 2 панели сравнения 256 vs 576."""
    durations = [0.0, 10.0, 30.0]
    sep_256 = [
        size_256["S0_no_pretrain"]["separability"],
        size_256["S1_pretrain_10s"]["separability"],
        size_256["S2_pretrain_30s"]["separability"],
    ]
    sep_576 = [
        size_576["S0_no_pretrain"]["separability"],
        size_576["S1_pretrain_10s"]["separability"],
        size_576["S2_pretrain_30s"]["separability"],
    ]
    delta_256 = [s - sep_256[0] for s in sep_256]
    delta_576 = [s - sep_576[0] for s in sep_576]

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))
    ax_a.plot(durations, sep_256, "o-", label="n_exc=256",
              color="darkblue", lw=2, ms=8)
    ax_a.plot(durations, sep_576, "s-", label="n_exc=576",
              color="darkred", lw=2, ms=8)
    ax_a.set_xlabel("pretrain duration per pattern, sec")
    ax_a.set_ylabel("separability = diag − off")
    ax_a.set_title("(a) separability — absolute")
    ax_a.legend(loc="lower right"); ax_a.grid(alpha=0.3)

    ax_b.plot(durations, delta_256, "o-",
              label="Δsep n_exc=256", color="darkblue", lw=2, ms=8)
    ax_b.plot(durations, delta_576, "s-",
              label="Δsep n_exc=576", color="darkred", lw=2, ms=8)
    ax_b.axhline(0.0, color="gray", linestyle=":", alpha=0.5)
    ax_b.set_xlabel("pretrain duration per pattern, sec")
    ax_b.set_ylabel("Δseparability vs S0 (effect of STDP)")
    ax_b.set_title("(b) Δseparability — STDP effect, baseline-removed")
    ax_b.legend(loc="lower right"); ax_b.grid(alpha=0.3)

    fig.suptitle("A2.5 — size comparison (256 vs 576)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A25_size_comparison.png", dpi=120)
    plt.close(fig)


def make_a25_verdict(
    size_256: dict[str, Any], size_576: dict[str, Any],
) -> dict[str, Any]:
    """Применить пороги §R.3.1 к sweep-результатам."""
    s_256 = [
        size_256["S0_no_pretrain"]["separability"],
        size_256["S1_pretrain_10s"]["separability"],
        size_256["S2_pretrain_30s"]["separability"],
    ]
    s_576 = [
        size_576["S0_no_pretrain"]["separability"],
        size_576["S1_pretrain_10s"]["separability"],
        size_576["S2_pretrain_30s"]["separability"],
    ]
    delta_256 = s_256[2] - s_256[0]
    delta_576 = s_576[2] - s_576[0]

    stdp_helps_256 = delta_256 >= 0.05
    stdp_helps_576 = delta_576 >= 0.05
    size_amplifies = (delta_576 - delta_256) >= 0.02
    size_increases_baseline = (s_576[0] - s_256[0]) > 0
    non_monotonic = (s_256[1] > s_256[2]) or (s_576[1] > s_576[2])

    if non_monotonic:
        summary = "non_monotonic"
    elif stdp_helps_256 and stdp_helps_576:
        summary = "stdp_helps_both"
    elif stdp_helps_256:
        summary = "stdp_helps_only_256"
    elif stdp_helps_576:
        summary = "stdp_helps_only_576"
    elif not stdp_helps_256 and not stdp_helps_576:
        summary = "stdp_negligible_both"
    else:
        summary = "other"

    return {
        "stdp_helps_on_256": bool(stdp_helps_256),
        "stdp_helps_on_576": bool(stdp_helps_576),
        "size_amplifies_stdp": bool(size_amplifies),
        "size_increases_baseline": bool(size_increases_baseline),
        "delta_sep_256": round(delta_256, 4),
        "delta_sep_576": round(delta_576, 4),
        "non_monotonic": bool(non_monotonic),
        "summary": summary,
        "thresholds": {
            "stdp_helps": 0.05,
            "size_amplifies": 0.02,
        },
    }


def run_a2_zero_control(
    seed: int = 42,
    pattern_name: str = "K",
    presentation_ms: float = 200.0,
    pause_ms: float = 1000.0,
    active_rate_hz: float = 80.0,
    inactive_rate_hz: float = 10.0,
    window_ms: tuple[float, float] = (50.0, 200.0),
) -> dict[str, Any]:
    """P.1 — A2-zero deterministic baseline control.

    Цель: проверить, не объясняется ли recall_corr в A2 v2 чистым
    детерминизмом отклика на одинаковую битмапу (без какого-либо
    обучения через STDP).

    Протокол (TASK PATCH §P.1):
    1. Сеть без pretrain (веса от torch.normal init, seed=42).
    2. γ=0, STDP frozen.
    3. Предъявление 1: 200 мс K → imprint_naive_K в окне [50, 200].
    4. Пауза 1000 мс (все входы 0 Гц).
    5. Предъявление 2: 200 мс K (другой Poisson seed) →
       recall_naive_K в окне [50, 200].
    6. corr_naive = pearson(imprint_naive_K, recall_naive_K).

    Verdict thresholds:
    * corr_naive >= 0.7 → "deterministic_baseline"
      → A2 v2 метрика recall_corr не доказывает обучение
    * corr_naive  < 0.5 → "stdp_dependent"
      → A2 v2 что-то реально мерил кроме детерминизма
    * 0.5 <= < 0.7   → "borderline"
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg_path = REPO_ROOT / "configs" / "baseline.yaml"
    cfg = load_config(cfg_path)
    dt = cfg["simulation"]["dt"]

    torch.manual_seed(seed)
    net = ACMSNNNetwork(config=cfg)
    _set_gamma(net, 0.0)
    net.stdp_ee.set_learning_enabled(False)  # никакого обучения
    net.reset()

    presentation_steps = int(round(presentation_ms / dt))
    pause_steps = int(round(pause_ms / dt))
    w0 = int(round(window_ms[0] / dt))
    w1 = int(round(window_ms[1] / dt))
    window_s = (window_ms[1] - window_ms[0]) / 1000.0

    input_vec = to_input_vector(PATTERNS[pattern_name])
    zero_in = torch.zeros(net.n_input)

    # Два разных Poisson stream — как в A2 v2 (input_rng vs recall_rng).
    rng_imprint = torch.Generator(); rng_imprint.manual_seed(seed)
    rng_recall = torch.Generator(); rng_recall.manual_seed(seed + 1)

    imprint_accum = torch.zeros(net.n_exc)
    recall_accum = torch.zeros(net.n_exc)
    n_imp_in = n_imp_e = n_imp_h = 0
    n_rec_in = n_rec_e = n_rec_h = 0

    # === Предъявление 1: imprint_naive ===
    for s in range(presentation_steps):
        spikes_in = _poisson_step_dual(
            input_vec, active_rate_hz, inactive_rate_hz, dt, rng_imprint
        )
        result = net.step(spikes_in, learn=True)  # learn=True OK (dw=0 через флаг)
        if w0 <= s < w1:
            imprint_accum += result["exc_spikes"]
        n_imp_in += int(spikes_in.sum().item())
        n_imp_e += int(result["exc_spikes"].sum().item())
        n_imp_h += int(result["inh_spikes"].sum().item())

    # === Пауза ===
    for _ in range(pause_steps):
        net.step(zero_in, learn=True)

    # === Предъявление 2: recall_naive ===
    for s in range(presentation_steps):
        spikes_in = _poisson_step_dual(
            input_vec, active_rate_hz, inactive_rate_hz, dt, rng_recall
        )
        result = net.step(spikes_in, learn=True)
        if w0 <= s < w1:
            recall_accum += result["exc_spikes"]
        n_rec_in += int(spikes_in.sum().item())
        n_rec_e += int(result["exc_spikes"].sum().item())
        n_rec_h += int(result["inh_spikes"].sum().item())

    imprint_naive = imprint_accum / window_s  # Hz
    recall_naive = recall_accum / window_s

    corr_naive = _correlation(recall_naive, imprint_naive)

    # Verdict.
    if corr_naive >= 0.7:
        verdict = "deterministic_baseline"
        interp = (
            "A2 v2 recall_corr=0.779 объясняется детерминизмом отклика. "
            "Метрика recall_corr несостоятельна как доказательство обучения."
        )
    elif corr_naive < 0.5:
        verdict = "stdp_dependent"
        interp = "A2 v2 мерил что-то кроме детерминизма."
    else:
        verdict = "borderline"
        interp = (
            "Пограничный случай: часть recall_corr в A2 v2 объясняется "
            "детерминизмом, часть может зависеть от обучения."
        )

    # Restore state.
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(True)

    # Сравнение с A2 v2 — для контекста.
    a2v2_corr = 0.7792  # из results JSON, рукой не дублирую — ссылочно

    return {
        "pattern": pattern_name,
        "seed": seed,
        "presentation_ms": presentation_ms,
        "pause_ms": pause_ms,
        "window_ms": list(window_ms),
        "active_rate_hz": active_rate_hz,
        "inactive_rate_hz": inactive_rate_hz,
        "gamma": 0.0,
        "stdp_enabled": False,
        "n_pretrain_repetitions": 0,
        "corr_naive_KK": round(corr_naive, 4),
        "a2_v2_recall_corr_for_reference": a2v2_corr,
        "imprint_naive_mean_hz": round(float(imprint_naive.mean().item()), 4),
        "imprint_naive_std_hz": round(float(imprint_naive.std().item()), 4),
        "imprint_naive_max_hz": round(float(imprint_naive.max().item()), 4),
        "imprint_naive_sparsity_above_1Hz": round(
            float((imprint_naive > 1.0).float().mean().item()), 4
        ),
        "recall_naive_mean_hz": round(float(recall_naive.mean().item()), 4),
        "recall_naive_std_hz": round(float(recall_naive.std().item()), 4),
        "diagnostic": {
            "presentation_1_input_spikes": n_imp_in,
            "presentation_1_exc_spikes": n_imp_e,
            "presentation_1_inh_spikes": n_imp_h,
            "presentation_2_input_spikes": n_rec_in,
            "presentation_2_exc_spikes": n_rec_e,
            "presentation_2_inh_spikes": n_rec_h,
        },
        "verdict": verdict,
        "interpretation": interp,
    }


def run_a2(
    seed: int = 42,
    pattern_name: str = "K",
    n_repetitions: int = 10,
    presentation_ms: float = 200.0,
    silence_ms: float = 50.0,
    recall_ms: float = 500.0,
    active_rate_hz: float = 80.0,
    inactive_rate_hz: float = 10.0,
    imprint_window_ms: tuple[float, float] = (50.0, 200.0),
    recall_window_ms: tuple[float, float] = (100.0, 500.0),
) -> dict[str, Any]:
    """A2 — STDP-обучение на одном паттерне K и recall без шума.

    Pretrain: γ=0, STDP on, ``n_repetitions`` × ``presentation_ms`` мс с
    Poisson ``active_rate_hz`` Гц на активных входах + ``inactive_rate_hz``
    Гц на неактивных (noise floor) + ``silence_ms`` мс полного молчания
    (0 Гц на ВСЕХ входах) между предъявлениями. Imprint — средняя firing
    rate exc-нейронов в окне ``imprint_window_ms`` от начала ПОСЛЕДНЕГО
    предъявления.

    Recall: STDP заморожен (``learning_enabled=False``, трассы продолжают
    обновляться), γ остаётся = 0 для чистоты теста STDP-сходимости.
    Pattern K без salt-and-pepper, ``recall_ms`` мс с теми же активным
    + noise floor rates. Firing rate в окне ``recall_window_ms``;
    коррелируется с imprint.

    Параметры (active 80 / inactive 10 / silence 0 Hz) — методологическая
    ревизия §B.1 от 13.05.2026 (см. A2_methodology_revision).

    γ восстанавливается до 2.0 в конце (на случай повторного использования
    объекта net).
    """
    from network.acm_snn import ACMSNNNetwork
    from utils.config import load_config

    cfg_path = REPO_ROOT / "configs" / "baseline.yaml"
    cfg = load_config(cfg_path)
    dt = cfg["simulation"]["dt"]

    # Net init: фиксируем глобальный seed → детерминистичный
    # weight/mask-init, идентичный canonical-прогону.
    torch.manual_seed(seed)
    net = ACMSNNNetwork(config=cfg)

    # γ=0 (pretrain в чисто-SNN режиме согласно §1.3).
    _set_gamma(net, 0.0)

    # Параметры в шагах.
    presentation_steps = int(round(presentation_ms / dt))
    silence_steps = int(round(silence_ms / dt))
    recall_steps = int(round(recall_ms / dt))
    imprint_start = int(round(imprint_window_ms[0] / dt))
    imprint_end = int(round(imprint_window_ms[1] / dt))
    recall_start = int(round(recall_window_ms[0] / dt))
    recall_end = int(round(recall_window_ms[1] / dt))

    n_exc = net.n_exc
    n_input = net.n_input
    pattern = PATTERNS[pattern_name]
    input_vec = to_input_vector(pattern)

    # Отдельный RNG для Poisson-входа: не контаминирует глобальное
    # состояние, делает прогон детерминированным независимо от net init.
    input_rng = torch.Generator()
    input_rng.manual_seed(seed)

    # Snapshot w_base ДО pretrain.
    w_base_before = net.syn_exc_exc.w_base.detach().clone()
    mask = net.syn_exc_exc.mask
    n_active_synapses = int(mask.sum().item())
    w_active_before = w_base_before[mask > 0]
    initial_mean = float(w_active_before.mean().item())

    # Reset state (мембрана, трассы, Ca²⁺, синаптические токи).
    net.reset()

    # Imprint accumulator — суммируем спайки exc в окне последнего предъявления.
    imprint_spikes_accum = torch.zeros(n_exc)

    # Диагностические трассы (биниг по 10 мс).
    bin_steps = int(round(10.0 / dt))  # 100 шагов = 10 мс
    diag_input: list[int] = []
    diag_exc: list[int] = []
    diag_inh: list[int] = []
    diag_label: list[str] = []  # 'P' презентация / 'S' silence

    def _flush_bin(label: str, ibuf: int, ebuf: int, hbuf: int) -> None:
        diag_input.append(ibuf)
        diag_exc.append(ebuf)
        diag_inh.append(hbuf)
        diag_label.append(label)

    # === PRETRAIN ===
    for rep in range(n_repetitions):
        is_last = (rep == n_repetitions - 1)
        # Предъявление паттерна.
        bin_i = bin_e = bin_h = 0
        bin_count = 0
        for s in range(presentation_steps):
            spikes_in = _poisson_step_dual(
                input_vec, active_rate_hz, inactive_rate_hz, dt, input_rng
            )
            result = net.step(spikes_in, learn=True)
            if is_last and imprint_start <= s < imprint_end:
                imprint_spikes_accum += result["exc_spikes"]
            bin_i += int(spikes_in.sum().item())
            bin_e += int(result["exc_spikes"].sum().item())
            bin_h += int(result["inh_spikes"].sum().item())
            bin_count += 1
            if bin_count == bin_steps:
                _flush_bin("P", bin_i, bin_e, bin_h)
                bin_i = bin_e = bin_h = 0
                bin_count = 0
        if bin_count > 0:
            _flush_bin("P", bin_i, bin_e, bin_h)
        # Inter-pattern silence.
        zero_in = torch.zeros(n_input)
        bin_i = bin_e = bin_h = 0
        bin_count = 0
        for _ in range(silence_steps):
            result = net.step(zero_in, learn=True)
            bin_e += int(result["exc_spikes"].sum().item())
            bin_h += int(result["inh_spikes"].sum().item())
            bin_count += 1
            if bin_count == bin_steps:
                _flush_bin("S", bin_i, bin_e, bin_h)
                bin_i = bin_e = bin_h = 0
                bin_count = 0
        if bin_count > 0:
            _flush_bin("S", bin_i, bin_e, bin_h)

    # Imprint firing rate (Hz) — спайки / длительность окна (в секундах).
    imprint_window_s = (imprint_window_ms[1] - imprint_window_ms[0]) / 1000.0
    imprint = imprint_spikes_accum / imprint_window_s  # (n_exc,) Hz

    # Snapshot w_base ПОСЛЕ pretrain.
    w_base_after = net.syn_exc_exc.w_base.detach().clone()
    w_active_after = w_base_after[mask > 0]
    w_min = float(net.syn_exc_exc.w_min)
    w_max = float(net.syn_exc_exc.w_max)

    hist_class, hist_fractions = _classify_histogram(
        w_active_after, w_min, w_max
    )
    bimodality_fraction = (
        hist_fractions["fraction_low"] + hist_fractions["fraction_high"]
    )

    # === RECALL ===
    net.stdp_ee.set_learning_enabled(False)

    recall_rate_accum = torch.zeros(n_exc)
    recall_spikes_history: list[torch.Tensor] = []
    recall_diag_input: list[int] = []
    recall_diag_exc: list[int] = []
    recall_diag_inh: list[int] = []

    # Отдельный seed для recall-входа (детерминизм, но другой поток).
    recall_rng = torch.Generator()
    recall_rng.manual_seed(seed + 1)

    bin_i = bin_e = bin_h = 0
    bin_count = 0
    for s in range(recall_steps):
        spikes_in = _poisson_step_dual(
            input_vec, active_rate_hz, inactive_rate_hz, dt, recall_rng
        )
        result = net.step(spikes_in, learn=True)  # learn=True OK: dw=0 через флаг
        recall_spikes_history.append(result["exc_spikes"].detach().clone())
        if recall_start <= s < recall_end:
            recall_rate_accum += result["exc_spikes"]
        bin_i += int(spikes_in.sum().item())
        bin_e += int(result["exc_spikes"].sum().item())
        bin_h += int(result["inh_spikes"].sum().item())
        bin_count += 1
        if bin_count == bin_steps:
            recall_diag_input.append(bin_i)
            recall_diag_exc.append(bin_e)
            recall_diag_inh.append(bin_h)
            bin_i = bin_e = bin_h = 0
            bin_count = 0
    if bin_count > 0:
        recall_diag_input.append(bin_i)
        recall_diag_exc.append(bin_e)
        recall_diag_inh.append(bin_h)

    recall_window_s = (recall_window_ms[1] - recall_window_ms[0]) / 1000.0
    recall_rate = recall_rate_accum / recall_window_s

    recall_corr = _correlation(recall_rate, imprint)

    # Восстанавливаем γ=2 (безопасность: net мог бы переиспользоваться).
    _set_gamma(net, 2.0)
    net.stdp_ee.set_learning_enabled(True)

    # Сохраняем imprint-тензор отдельным файлом.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(imprint, RESULTS_DIR / f"A2_imprint_{pattern_name}.pt")

    # Сводка диагностики (для отчёта чекпоинта при fail).
    pretrain_total_input = sum(diag_input)
    pretrain_total_exc = sum(diag_exc)
    pretrain_total_inh = sum(diag_inh)
    recall_total_input = sum(recall_diag_input)
    recall_total_exc = sum(recall_diag_exc)
    recall_total_inh = sum(recall_diag_inh)

    summary = {
        "pattern": pattern_name,
        "seed": seed,
        "version": "v2_revised_rates_2026_05_13",
        "n_repetitions": n_repetitions,
        "presentation_ms": presentation_ms,
        "silence_ms": silence_ms,
        "active_rate_hz": active_rate_hz,
        "inactive_rate_hz": inactive_rate_hz,
        "silence_rate_hz": 0.0,
        "imprint_window_ms": list(imprint_window_ms),
        "recall_window_ms": list(recall_window_ms),
        "gamma_pretrain": 0.0,
        "gamma_recall": 0.0,
        "n_active_synapses": n_active_synapses,
        "pretrain_w_base_mean_before": round(initial_mean, 6),
        "pretrain_w_base_mean_after": round(
            float(w_active_after.mean().item()), 6
        ),
        "pretrain_w_base_std_before": round(
            float(w_active_before.std().item()), 6
        ),
        "pretrain_w_base_std_after": round(
            float(w_active_after.std().item()), 6
        ),
        "pretrain_w_base_min_after": round(
            float(w_active_after.min().item()), 6
        ),
        "pretrain_w_base_max_after": round(
            float(w_active_after.max().item()), 6
        ),
        "pretrain_w_base_fraction_low": round(hist_fractions["fraction_low"], 4),
        "pretrain_w_base_fraction_mid": round(hist_fractions["fraction_mid"], 4),
        "pretrain_w_base_fraction_high": round(
            hist_fractions["fraction_high"], 4
        ),
        "pretrain_w_base_bimodality": round(bimodality_fraction, 4),
        "pretrain_w_base_histogram_class": hist_class,
        "imprint_mean_hz": round(float(imprint.mean().item()), 4),
        "imprint_std_hz": round(float(imprint.std().item()), 4),
        "imprint_min_hz": round(float(imprint.min().item()), 4),
        "imprint_max_hz": round(float(imprint.max().item()), 4),
        "imprint_sparsity_above_1hz": round(
            float((imprint > 1.0).float().mean().item()), 4
        ),
        "recall_corr_no_noise": round(recall_corr, 4),
        "recall_firing_rate_mean_hz": round(
            float(recall_rate.mean().item()), 4
        ),
        "recall_firing_rate_max_hz": round(
            float(recall_rate.max().item()), 4
        ),
        "pass_threshold": A2_RECALL_CORR_THRESHOLD,
        "all_pass": bool(recall_corr >= A2_RECALL_CORR_THRESHOLD),
        "diagnostic": {
            "pretrain_total_input_spikes": pretrain_total_input,
            "pretrain_total_exc_spikes": pretrain_total_exc,
            "pretrain_total_inh_spikes": pretrain_total_inh,
            "recall_total_input_spikes": recall_total_input,
            "recall_total_exc_spikes": recall_total_exc,
            "recall_total_inh_spikes": recall_total_inh,
        },
    }

    # === PLOT 4-панель ===
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    ax_hb, ax_ha, ax_rast, ax_rate = axes.flat

    # (a) Гистограмма w_base ДО.
    ax_hb.hist(
        w_active_before.numpy(), bins=40,
        range=(w_min, w_max), color="steelblue", edgecolor="black",
    )
    ax_hb.set_title(
        f"(a) w_base before pretrain  "
        f"mean={initial_mean:.3f}, std={w_active_before.std():.3f}"
    )
    ax_hb.set_xlabel("w_base"); ax_hb.set_ylabel("count")

    # (b) Гистограмма w_base ПОСЛЕ.
    ax_ha.hist(
        w_active_after.numpy(), bins=40,
        range=(w_min, w_max), color="indianred", edgecolor="black",
    )
    ax_ha.set_title(
        f"(b) w_base after pretrain  "
        f"mean={w_active_after.mean():.3f}, std={w_active_after.std():.3f}\n"
        f"class={hist_class}, "
        f"low={hist_fractions['fraction_low']:.2f}, "
        f"mid={hist_fractions['fraction_mid']:.2f}, "
        f"high={hist_fractions['fraction_high']:.2f}"
    )
    ax_ha.set_xlabel("w_base"); ax_ha.set_ylabel("count")

    # (c) Raster plot recall (exc spikes).
    rast = torch.stack(recall_spikes_history).numpy()  # (steps, n_exc)
    t_ms = np.arange(rast.shape[0]) * dt
    spike_times, spike_neurons = np.where(rast > 0)
    ax_rast.scatter(
        t_ms[spike_times], spike_neurons,
        s=1, color="black", marker=".",
    )
    ax_rast.set_xlim(0, recall_ms)
    ax_rast.set_ylim(-1, n_exc)
    ax_rast.axvline(recall_window_ms[0], color="green", linestyle="--",
                    label=f"recall window {recall_window_ms[0]:.0f}–"
                          f"{recall_window_ms[1]:.0f} ms")
    ax_rast.axvline(recall_window_ms[1], color="green", linestyle="--")
    ax_rast.set_title(f"(c) recall raster (γ={0.0}, STDP frozen)")
    ax_rast.set_xlabel("t, ms"); ax_rast.set_ylabel("exc neuron")
    ax_rast.legend(loc="upper right", fontsize=8)

    # (d) Firing rate vector recall vs imprint.
    order = torch.argsort(imprint, descending=True)
    ax_rate.plot(imprint[order].numpy(), label="imprint (last pretrain)",
                 color="steelblue")
    ax_rate.plot(recall_rate[order].numpy(), label="recall (no noise)",
                 color="indianred", alpha=0.85)
    ax_rate.set_title(
        f"(d) firing rate vs imprint  corr={recall_corr:.3f}, "
        f"threshold={A2_RECALL_CORR_THRESHOLD:.1f}, "
        f"pass={summary['all_pass']}"
    )
    ax_rate.set_xlabel("exc neuron (sorted by imprint)")
    ax_rate.set_ylabel("firing rate, Hz")
    ax_rate.legend(loc="upper right")

    fig.suptitle(
        f"A2: single-pattern STDP convergence (pattern={pattern_name}, "
        f"γ=0, seed={seed})", fontsize=13,
    )
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "A2_single_pattern.png", dpi=120)
    plt.close(fig)

    # === Диагностический plot: спайки/10мс по времени ===
    fig2, (ax_p, ax_r) = plt.subplots(2, 1, figsize=(13, 7), sharey=True)

    # Pretrain: ось X = real time от 0 до n_reps * (presentation+silence) мс.
    t_pre = np.arange(len(diag_input)) * 10.0  # ms
    ax_p.plot(t_pre, diag_input, label="input spikes/10ms",
              color="gray", lw=0.7)
    ax_p.plot(t_pre, diag_exc, label="exc spikes/10ms",
              color="indianred", lw=0.9)
    ax_p.plot(t_pre, diag_inh, label="inh spikes/10ms",
              color="steelblue", lw=0.9)
    # Закрасить silence-бины.
    for i, lab in enumerate(diag_label):
        if lab == "S":
            ax_p.axvspan(t_pre[i] - 5, t_pre[i] + 5, color="lightgray",
                         alpha=0.3, lw=0)
    ax_p.set_title(
        f"pretrain ({n_repetitions} reps × {presentation_ms:.0f}+"
        f"{silence_ms:.0f} ms, γ=0, STDP on). "
        f"totals: input={pretrain_total_input}, "
        f"exc={pretrain_total_exc}, inh={pretrain_total_inh}"
    )
    ax_p.set_xlabel("t, ms (cumulative pretrain)")
    ax_p.set_ylabel("spikes per 10 ms (whole population)")
    ax_p.legend(loc="upper right", fontsize=9)

    t_rec = np.arange(len(recall_diag_input)) * 10.0
    ax_r.plot(t_rec, recall_diag_input, label="input spikes/10ms",
              color="gray", lw=0.7)
    ax_r.plot(t_rec, recall_diag_exc, label="exc spikes/10ms",
              color="indianred", lw=0.9)
    ax_r.plot(t_rec, recall_diag_inh, label="inh spikes/10ms",
              color="steelblue", lw=0.9)
    ax_r.axvline(recall_window_ms[0], color="green", linestyle="--",
                 label="recall window")
    ax_r.axvline(recall_window_ms[1], color="green", linestyle="--")
    ax_r.set_title(
        f"recall ({recall_ms:.0f} ms, γ=0, STDP frozen). "
        f"totals: input={recall_total_input}, "
        f"exc={recall_total_exc}, inh={recall_total_inh}"
    )
    ax_r.set_xlabel("t, ms (recall)"); ax_r.set_ylabel("spikes per 10 ms")
    ax_r.legend(loc="upper right", fontsize=9)

    fig2.suptitle(
        f"A2 diagnostic: population spike rate over time", fontsize=13,
    )
    fig2.tight_layout()
    fig2.savefig(RESULTS_DIR / "A2_diagnostic.png", dpi=120)
    plt.close(fig2)

    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subexp",
        choices=["A1", "A2_sanity", "A2", "A2_zero",
                 "A25_Q1", "A25_256", "A25_576", "A25_report",
                 "A3", "A4", "A5", "all"],
        default="A1",
        help="Какой суб-эксперимент запустить.",
    )
    args = parser.parse_args(argv)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = _load_results()
    results.setdefault("_meta", {"sub_experiments_done": []})
    # Зафиксируем методологическую ревизию (Q2 студента, 13.05.2026).
    results["A2_methodology_revision"] = A2_METHODOLOGY_REVISION

    done = set(results["_meta"]["sub_experiments_done"])

    targets = (
        ["A1", "A2_sanity", "A2", "A3", "A4", "A5"] if args.subexp == "all"
        else [args.subexp]
    )
    for tag in targets:
        if tag == "A1":
            print("[A1] running pattern analysis...", file=sys.stderr)
            summary = run_a1()
            results["A1_patterns"] = summary
            done.add("A1")
            print(
                f"[A1] max overlap={summary['max_pairwise_overlap']:.3f}, "
                f"min Hamming={summary['min_hamming_distance']}, "
                f"all_pass={summary['all_pass']}",
                file=sys.stderr,
            )
        elif tag == "A2_sanity":
            print("[A2_sanity] running 500ms drive sanity-check...",
                  file=sys.stderr)
            summary = run_a2_sanity()
            results["A2_sanity"] = summary
            done.add("A2_sanity")
            print(
                f"[A2_sanity] mean_exc={summary['mean_exc_firing_rate_hz']:.2f} Гц, "
                f"mean_inh={summary['mean_inh_firing_rate_hz']:.2f} Гц, "
                f"verdict={summary['verdict']}, "
                f"recommendation={summary['recommendation']}",
                file=sys.stderr,
            )
        elif tag == "A2":
            print("[A2] running single-pattern STDP convergence (v2)...",
                  file=sys.stderr)
            summary = run_a2()
            results["A2_single_pattern"] = summary
            done.add("A2")
            print(
                f"[A2] hist_class={summary['pretrain_w_base_histogram_class']}, "
                f"recall_corr={summary['recall_corr_no_noise']:.3f}, "
                f"all_pass={summary['all_pass']}",
                file=sys.stderr,
            )
        elif tag == "A2_zero":
            print("[A2_zero] running deterministic baseline control (P.1)...",
                  file=sys.stderr)
            summary = run_a2_zero_control()
            results["A2_zero_control"] = summary
            done.add("A2_zero")
            print(
                f"[A2_zero] corr_naive_KK={summary['corr_naive_KK']:.4f} "
                f"(A2 v2 ref={summary['a2_v2_recall_corr_for_reference']:.4f}), "
                f"verdict={summary['verdict']}",
                file=sys.stderr,
            )
        elif tag == "A25_Q1":
            print("[A25_Q1] running sanity check on n_exc=576...",
                  file=sys.stderr)
            summary = run_a25_q1_sanity_576()
            results.setdefault("A25_separability", {})
            results["A25_separability"]["Q1_sanity_576"] = summary
            done.add("A25_Q1")
            print(
                f"[A25_Q1] mean_exc={summary['mean_exc_firing_rate_hz']:.2f} Гц, "
                f"mean_inh={summary['mean_inh_firing_rate_hz']:.2f} Гц, "
                f"verdict={summary['verdict']}",
                file=sys.stderr,
            )
        elif tag == "A25_256":
            print("[A25_256] sweep S0/S1/S2 on n_exc=256...", file=sys.stderr)
            sweep = run_a25_sweep(
                config_path="configs/baseline.yaml", label="256",
            )
            results.setdefault("A25_separability", {})
            results["A25_separability"]["size_256"] = sweep
            done.add("A25_256")
            print(
                f"[A25_256] done. "
                f"S0={sweep['S0_no_pretrain']['separability']:.4f}, "
                f"S1={sweep['S1_pretrain_10s']['separability']:.4f}, "
                f"S2={sweep['S2_pretrain_30s']['separability']:.4f}",
                file=sys.stderr,
            )
        elif tag == "A25_576":
            print("[A25_576] sweep S0/S1/S2 on n_exc=576...", file=sys.stderr)
            sweep = run_a25_sweep(
                config_path="configs/snan_recon_576.yaml", label="576",
            )
            results.setdefault("A25_separability", {})
            results["A25_separability"]["size_576"] = sweep
            done.add("A25_576")
            print(
                f"[A25_576] done. "
                f"S0={sweep['S0_no_pretrain']['separability']:.4f}, "
                f"S1={sweep['S1_pretrain_10s']['separability']:.4f}, "
                f"S2={sweep['S2_pretrain_30s']['separability']:.4f}",
                file=sys.stderr,
            )
        elif tag == "A25_report":
            print("[A25_report] generating verdict + size comparison plot...",
                  file=sys.stderr)
            sep_block = results.get("A25_separability", {})
            if "size_256" not in sep_block or "size_576" not in sep_block:
                print("[A25_report] ERROR: size_256 or size_576 missing",
                      file=sys.stderr)
                return 1
            verdict = make_a25_verdict(
                sep_block["size_256"], sep_block["size_576"]
            )
            sep_block["verdict"] = verdict
            make_a25_size_comparison_plot(
                sep_block["size_256"], sep_block["size_576"]
            )
            done.add("A25_report")
            print(
                f"[A25_report] verdict={verdict['summary']}, "
                f"delta_256={verdict['delta_sep_256']}, "
                f"delta_576={verdict['delta_sep_576']}",
                file=sys.stderr,
            )
        else:
            print(f"[{tag}] not yet implemented", file=sys.stderr)

    results["_meta"]["sub_experiments_done"] = sorted(done)
    _save_results(results)
    print(f"[done] results: {RESULTS_JSON}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
