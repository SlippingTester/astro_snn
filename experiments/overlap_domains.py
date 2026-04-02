"""Эксперимент: перекрытие доменов астроцитов (sigma=0, 0.5, 1.0)."""

import torch
import yaml
import copy
import math
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def generate_switching_input(n_steps, n_input, dt,
                              steps_per_phase=10000):
    """A(0-10с) → B(10-20с) → A(20-30с) → тишина(30-40с)."""
    spikes = torch.zeros(n_steps, n_input)
    rate_high = 50.0
    rate_low = 20.0
    half = n_input // 2

    for t in range(n_steps):
        phase = t // steps_per_phase
        if phase == 0 or phase == 2:
            probs = torch.full((n_input,), rate_low * dt / 1000)
            probs[:half] = rate_high * dt / 1000
        elif phase == 1:
            probs = torch.full((n_input,), rate_low * dt / 1000)
            probs[half:] = rate_high * dt / 1000
        else:
            probs = torch.zeros(n_input)
        spikes[t] = torch.bernoulli(probs)

    return spikes


def run_single(cfg, input_spikes, label):
    """Прогон одной конфигурации."""
    torch.manual_seed(42)
    net = ACMSNNNetwork(cfg)
    net.reset()  # ← не reset_state()

    history = net.run(input_spikes)

    n_exc = cfg["architecture"]["n_excitatory"]  # ← не "network"
    n_steps = input_spikes.shape[0]
    dt = cfg["simulation"]["dt"]
    total_time = n_steps * dt / 1000

    # Спайки E
    spike_hist = history["exc_spikes"]  # уже stacked в run()
    e_rate = spike_hist.sum().item() / (n_exc * total_time)

    # Ca²⁺
    ca_hist = history["ca"]  # уже stacked
    ca_max = ca_hist.max().item()

    # Ca²⁺ разброс между доменами
    ca_std_over_time = ca_hist.std(dim=1)
    ca_mean_std = ca_std_over_time.mean().item()
    ca_max_std = ca_std_over_time.max().item()

    # w_base
    w_base = net.syn_exc_exc.w_base.detach()
    w_mean = w_base.mean().item()
    w_std = w_base.std().item()

    # w_eff — список float
    w_eff_hist = torch.tensor(history["w_eff_mean"])  # ← не torch.stack

    print(f"  [{label}]")
    print(f"    E rate:           {e_rate:.1f} Гц")
    print(f"    Ca²⁺ max:         {ca_max:.4f}")
    print(f"    Ca²⁺ std (средн): {ca_mean_std:.6f}")
    print(f"    Ca²⁺ std (макс):  {ca_max_std:.6f}")
    print(f"    w_base mean:      {w_mean:.6f}")
    print(f"    w_base std:       {w_std:.6f}")

    return {
        "e_rate": e_rate,
        "ca_max": ca_max,
        "ca_mean_std": ca_mean_std,
        "ca_max_std": ca_max_std,
        "w_mean": w_mean,
        "w_std": w_std,
        "ca_hist": ca_hist,
        "spike_hist": spike_hist,
        "w_eff_hist": w_eff_hist,
        "w_base": w_base.clone(),
    }


def main():
    cfg = yaml.safe_load(open("../configs/default_config2.yaml"))

    dt = cfg["simulation"]["dt"]
    n_input = cfg["architecture"]["n_input"]  # ← не "network"
    steps_per_phase = int(10_000 / dt)
    n_steps = steps_per_phase * 4
    cfg["_override_input_conn_prob"] = 0.8
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ: ПЕРЕКРЫТИЕ ДОМЕНОВ АСТРОЦИТОВ")
    print("=" * 60)
    print(f"Сценарий: A(0-10с) → B(10-20с) → A(20-30с) → тишина(30-40с)")

    torch.manual_seed(42)
    input_spikes = generate_switching_input(
        n_steps, n_input, dt, steps_per_phase
    )
    print(f"Входных спайков: {input_spikes.sum().item():.0f}")

    sigmas = [0.0, 0.5, 1.0]
    labels = [
        "Без перекрытия (σ=0)",
        "Слабое перекрытие (σ=0.5)",
        "Умеренное перекрытие (σ=1.0)",
    ]
    colors = ["#2196F3", "#FF9800", "#4CAF50"]
    results = []

    for sigma, label in zip(sigmas, labels):
        print(f"\n--- {label} ---")
        cfg_run = copy.deepcopy(cfg)
        cfg_run["astrocytes"]["overlap_sigma"] = sigma
        cfg_run["astrocytes"]["gamma"] = 2.0

        res = run_single(cfg_run, input_spikes, label)
        res["sigma"] = sigma
        res["label"] = label
        results.append(res)

    # ============================================================
    # СВОДНАЯ ТАБЛИЦА
    # ============================================================
    print("\n" + "=" * 70)
    print("СВОДКА")
    print("=" * 70)
    print(f"{'Метрика':<25} {'σ=0':>12} {'σ=0.5':>12} {'σ=1.0':>12}")
    print("-" * 70)
    metrics = [
        ("E rate (Гц)", "e_rate", ".1f"),
        ("Ca²⁺ max", "ca_max", ".4f"),
        ("Ca²⁺ std (средн)", "ca_mean_std", ".6f"),
        ("Ca²⁺ std (макс)", "ca_max_std", ".6f"),
        ("w_base mean", "w_mean", ".6f"),
        ("w_base std", "w_std", ".6f"),
    ]
    for name, key, fmt in metrics:
        vals = [f"{r[key]:{fmt}}" for r in results]
        print(f"{name:<25} {vals[0]:>12} {vals[1]:>12} {vals[2]:>12}")

    # ============================================================
    # ГРАФИКИ
    # ============================================================
    Path("../results").mkdir(exist_ok=True)

    # Количество астроцитов — из первого прогона
    n_astro = results[0]["ca_hist"].shape[1]
    n_exc = cfg["architecture"]["n_excitatory"]
    neurons_per_astro = n_exc // n_astro
    time_ms = np.arange(n_steps) * dt
    phase_lines = [10000, 20000, 30000]

    # --- График 1: Ca²⁺ динамика (3 панели) ---
    fig1, axes1 = plt.subplots(1, 3, figsize=(18, 5))
    fig1.suptitle("Кальциевая динамика: влияние перекрытия доменов",
                  fontsize=14)

    for idx, (res, label, color) in enumerate(
        zip(results, labels, colors)
    ):
        ax = axes1[idx]
        ca = res["ca_hist"].numpy()
        step = max(1, len(time_ms) // 2000)
        for j in range(n_astro):
            ax.plot(time_ms[::step], ca[::step, j],
                    alpha=0.4, linewidth=0.8, color=color)
        ax.axhline(y=cfg["astrocytes"].get("ca_threshold", 0.3),
                   color="red", linestyle="--", alpha=0.5,
                   label="Порог")
        for pl in phase_lines:
            ax.axvline(x=pl, color="gray", linestyle="--", alpha=0.3)
        ax.set_title(label)
        ax.set_xlabel("Время (мс)")
        ax.set_ylabel("Ca²⁺")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig("../results/overlap_calcium.png", dpi=150)
    print("\nГрафик: results/overlap_calcium.png")

    # --- График 2: Ca²⁺ разброс между доменами ---
    fig2, ax2 = plt.subplots(1, 1, figsize=(12, 5))
    fig2.suptitle("Разброс Ca²⁺ между доменами (std по астроцитам)",
                  fontsize=14)

    for res, label, color in zip(results, labels, colors):
        ca_std = res["ca_hist"].std(dim=1).numpy()
        step = max(1, len(time_ms) // 2000)
        ax2.plot(time_ms[::step], ca_std[::step],
                 label=label, color=color, linewidth=1.5)

    for pl in phase_lines:
        ax2.axvline(x=pl, color="gray", linestyle="--", alpha=0.3)
    ax2.set_xlabel("Время (мс)")
    ax2.set_ylabel("std(Ca²⁺) по астроцитам")
    ax2.legend()
    plt.tight_layout()
    plt.savefig("../results/overlap_ca_std.png", dpi=150)
    print("График: results/overlap_ca_std.png")

    # --- График 3: Гистограммы w_base ---
    fig3, axes3 = plt.subplots(1, 3, figsize=(18, 5))
    fig3.suptitle("Распределение w_base после обучения", fontsize=14)

    for idx, (res, label, color) in enumerate(
        zip(results, labels, colors)
    ):
        ax = axes3[idx]
        w = res["w_base"].numpy().flatten()
        w = w[w > 0]
        ax.hist(w, bins=50, color=color, alpha=0.7, edgecolor="white")
        ax.axvline(x=w.mean(), color="red", linestyle="--",
                   linewidth=1.5,
                   label=f"среднее: {w.mean():.4f}")
        ax.set_title(label)
        ax.set_xlabel("w_base")
        ax.set_ylabel("Кол-во связей")
        ax.legend()

    plt.tight_layout()
    plt.savefig("../results/overlap_weights.png", dpi=150)
    print("График: results/overlap_weights.png")

    # --- График 4: w_base по доменам ---
    fig4, axes4 = plt.subplots(1, 3, figsize=(18, 5))
    fig4.suptitle("Средний w_base по доменам астроцитов", fontsize=14)

    for idx, (res, label, color) in enumerate(
        zip(results, labels, colors)
    ):
        ax = axes4[idx]
        w = res["w_base"]
        domain_means = []
        for j in range(n_astro):
            start = j * neurons_per_astro
            end = (j + 1) * neurons_per_astro
            domain_w = w[start:end, :].mean().item()
            domain_means.append(domain_w)
        ax.bar(range(n_astro), domain_means, color=color, alpha=0.7)
        ax.axhline(y=0.5, color="red", linestyle="--", alpha=0.5,
                   label="Начальное (0.5)")
        ax.set_title(label)
        ax.set_xlabel("Домен (астроцит)")
        ax.set_ylabel("Средний w_base")
        ax.legend(fontsize=8)
        ax.set_ylim(0, 0.7)

    plt.tight_layout()
    plt.savefig("../results/overlap_domain_weights.png", dpi=150)
    print("График: results/overlap_domain_weights.png")

    plt.show()


if __name__ == "__main__":
    main()