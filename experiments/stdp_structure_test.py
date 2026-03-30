"""Тесты STDP: связность + структурированные паттерны."""

import torch
import yaml
import copy
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def generate_structured_input(n_steps, n_input, dt, pattern_freq=50.0):
    """Структурированный вход: синхронные залпы каждые 1/freq секунд.

    Паттерн A: нейроны 0–31 залпом каждые 20 мс
    Паттерн B: нейроны 32–63 залпом каждые 20 мс
    Между залпами — тишина (создаёт чёткую временную структуру)
    """
    input_spikes = torch.zeros(n_steps, n_input)
    interval_steps = int(1000.0 / pattern_freq / dt)  # 200 шагов = 20 мс

    steps_pattern = int(10000.0 / dt)  # 10 сек на паттерн
    steps_pause = int(5000.0 / dt)  # 5 сек тишина
    steps_cycle = 2 * steps_pattern + steps_pause  # 25 сек

    for t in range(n_steps):
        cycle_pos = t % steps_cycle

        if cycle_pos < steps_pattern:
            # Паттерн A: залп нейронов 0–31 каждые interval_steps
            if cycle_pos % interval_steps == 0:
                # ~80% нейронов в залпе (стохастичность)
                active = torch.rand(32) < 0.8
                input_spikes[t, :32] = active.float()
        elif cycle_pos < 2 * steps_pattern:
            # Паттерн B: залп нейронов 32–63
            local_pos = cycle_pos - steps_pattern
            if local_pos % interval_steps == 0:
                active = torch.rand(32) < 0.8
                input_spikes[t, 32:] = active.float()
        # else: тишина

    return input_spikes


def generate_poisson_input(n_steps, n_input, dt):
    """Пуассоновский вход (как раньше)."""
    input_spikes = torch.zeros(n_steps, n_input)
    p_pattern = 50.0 * dt / 1000
    p_noise = 10.0 * dt / 1000

    steps_pattern = int(10000.0 / dt)
    steps_pause = int(5000.0 / dt)
    steps_cycle = 2 * steps_pattern + steps_pause

    for t in range(n_steps):
        cycle_pos = t % steps_cycle
        if cycle_pos < steps_pattern:
            input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()
        elif cycle_pos < 2 * steps_pattern:
            input_spikes[t, 32:] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, :32] = (torch.rand(32) < p_noise).float()

    return input_spikes


def run_test(config, input_spikes, label):
    """Прогнать 3 цикла и вернуть метрики + w_base."""
    torch.manual_seed(42)
    net = ACMSNNNetwork(config)
    dt = config["simulation"]["dt"]
    n_exc = config["architecture"]["n_excitatory"]

    w_base_init = net.syn_exc_exc.w_base.detach().clone()

    # Прогоняем шаг за шагом
    net.reset()
    w_eff_history = []

    for t in range(input_spikes.shape[0]):
        result = net.step(input_spikes[t], learn=True)
        if t % 1000 == 0:  # каждые 100 мс
            w_eff_history.append(result["w_eff_mean"])

    w_base_final = net.syn_exc_exc.w_base.detach().clone()
    mask = net.syn_exc_exc.mask.bool()

    w_init_vals = w_base_init[mask]
    w_final_vals = w_base_final[mask]

    delta_mean = (w_final_vals.mean() - w_init_vals.mean()).item()
    delta_std = (w_final_vals.std() - w_init_vals.std()).item()

    print(f"\n  [{label}]")
    print(f"  w_base: {w_init_vals.mean():.6f} → {w_final_vals.mean():.6f} "
          f"(Δ = {delta_mean:+.6f})")
    print(f"  w_std:  {w_init_vals.std():.6f} → {w_final_vals.std():.6f} "
          f"(Δ = {delta_std:+.6f})")

    return {
        "label": label,
        "w_init": w_init_vals,
        "w_final": w_final_vals,
        "delta_mean": delta_mean,
        "delta_std": delta_std,
        "w_eff_history": w_eff_history,
    }


def main():
    print("=" * 60)
    print("ТЕСТЫ STDP: связность + структурированные паттерны")
    print("=" * 60)

    config_path = Path("../configs/default_config2.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    dt = base_config["simulation"]["dt"]
    n_input = base_config["architecture"]["n_input"]

    # 3 цикла × 25 сек = 75 сек
    n_cycles = 3
    duration_ms = n_cycles * 25000.0
    n_steps = int(duration_ms / dt)

    print(f"Длительность: {duration_ms / 1000:.0f} сек ({n_cycles} цикла)")

    # ============================================================
    # ТЕСТ 1: Sweep conn_prob входных синапсов (Пуассоновский вход)
    # ============================================================
    print("\n" + "=" * 60)
    print("ТЕСТ 1: Sweep conn_prob входных синапсов")
    print("=" * 60)

    torch.manual_seed(42)
    input_poisson = generate_poisson_input(n_steps, n_input, dt)

    cp_values = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    test1_results = []

    for cp in cp_values:
        cfg = copy.deepcopy(base_config)
        cfg["_override_input_conn_prob"] = cp

        print(f"\n  conn_prob_input = {cp}")
        r = run_test(cfg, input_poisson, f"conn_prob={cp}")
        r["conn_prob"] = cp
        test1_results.append(r)

    # ============================================================
    # ТЕСТ 2: Структурированный паттерн, conn_prob=1.0
    # ============================================================
    print("\n" + "=" * 60)
    print("ТЕСТ 2: Структурированный паттерн (conn_prob=1.0)")
    print("=" * 60)

    torch.manual_seed(42)
    input_struct = generate_structured_input(n_steps, n_input, dt)
    print(f"  Входных спайков (структ.): {input_struct.sum().item():.0f}")
    print(f"  Входных спайков (Пуассон): {input_poisson.sum().item():.0f}")

    cfg2 = copy.deepcopy(base_config)
    r_struct_full = run_test(cfg2, input_struct, "Структ. паттерн, cp=1.0")

    cfg2b = copy.deepcopy(base_config)
    r_poisson_full = run_test(cfg2b, input_poisson, "Пуассон, cp=1.0")

    # ============================================================
    # ТЕСТ 3: Структурированный паттерн + сниженная связность
    # ============================================================
    print("\n" + "=" * 60)
    print("ТЕСТ 3: Структурированный паттерн + conn_prob=0.2")
    print("=" * 60)

    cfg3 = copy.deepcopy(base_config)
    cfg3["_override_input_conn_prob"] = 0.8
    r_struct_sparse = run_test(cfg3, input_struct, "Структ. паттерн, cp=0.2")

    cfg3b = copy.deepcopy(base_config)
    cfg3b["_override_input_conn_prob"] = 0.8
    r_poisson_sparse = run_test(cfg3b, input_poisson, "Пуассон, cp=0.2")

    # ============================================================
    # ВИЗУАЛИЗАЦИЯ
    # ============================================================

    # График 1: Тест 1 — Δw_base vs conn_prob
    fig1, ax1 = plt.subplots(1, 1, figsize=(8, 5))
    cps = [r["conn_prob"] for r in test1_results]
    deltas = [r["delta_mean"] for r in test1_results]
    delta_stds = [r["delta_std"] for r in test1_results]

    colors = ['#0F6E56' if d >= 0 else '#A32D2D' for d in deltas]
    ax1.bar(range(len(cps)), deltas, color=colors, alpha=0.8)
    ax1.set_xticks(range(len(cps)))
    ax1.set_xticklabels([str(c) for c in cps])
    ax1.set_xlabel('conn_prob (Input→E)')
    ax1.set_ylabel('Δw_base (среднее)')
    ax1.set_title('Тест 1: Влияние связности входа на STDP')
    ax1.axhline(y=0, color='gray', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('../results/test_stdp_conn_prob2.png', dpi=150)
    plt.show()

    # График 2: Сравнение Пуассон vs Структурированный
    fig2, axes2 = plt.subplots(2, 2, figsize=(14, 10))
    fig2.suptitle('Тесты 2–3: Пуассон vs Структурированный паттерн', fontsize=14)

    comparisons = [
        (r_poisson_full, r_struct_full, "conn_prob=1.0"),
        (r_poisson_sparse, r_struct_sparse, "conn_prob=0.2"),
    ]

    for row, (r_pois, r_str, title) in enumerate(comparisons):
        # Гистограммы
        bins = np.linspace(0.1, 0.9, 60)

        axes2[row, 0].hist(r_pois["w_final"].numpy(), bins=bins,
                           alpha=0.6, color='#888780', label='Пуассон')
        axes2[row, 0].hist(r_str["w_final"].numpy(), bins=bins,
                           alpha=0.6, color='#534AB7', label='Структ.')
        axes2[row, 0].axvline(x=r_pois["w_final"].mean().item(), color='#888780',
                              linestyle='--', linewidth=1.5)
        axes2[row, 0].axvline(x=r_str["w_final"].mean().item(), color='#534AB7',
                              linestyle='--', linewidth=1.5)
        axes2[row, 0].set_title(f'{title}: распределение w_base')
        axes2[row, 0].set_xlabel('w_base')
        axes2[row, 0].legend()

        # Δw summary
        labels = ['Пуассон', 'Структ.']
        means = [r_pois["delta_mean"], r_str["delta_mean"]]
        stds = [r_pois["delta_std"], r_str["delta_std"]]

        x = range(2)
        colors_m = ['#0F6E56' if m >= 0 else '#A32D2D' for m in means]
        axes2[row, 1].bar(x, means, color=colors_m, alpha=0.8)
        axes2[row, 1].set_xticks(x)
        axes2[row, 1].set_xticklabels(labels)
        axes2[row, 1].set_ylabel('Δw_base (среднее)')
        axes2[row, 1].set_title(f'{title}: изменение средних весов')
        axes2[row, 1].axhline(y=0, color='gray', linewidth=0.5)

        # Подпись Δstd
        for i, (m, s) in enumerate(zip(means, stds)):
            axes2[row, 1].text(i, m + 0.0001 if m >= 0 else m - 0.0005,
                               f'Δstd={s:+.6f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig('../results/test_stdp_structure2.png', dpi=150)
    plt.show()

    # ============================================================
    # СВОДКА
    # ============================================================
    print("\n" + "=" * 60)
    print("СВОДКА ТЕСТОВ STDP")
    print("=" * 60)

    print("\nТест 1 — conn_prob входа:")
    for r in test1_results:
        print(f"  cp={r['conn_prob']}: Δw_mean={r['delta_mean']:+.6f}, "
              f"Δw_std={r['delta_std']:+.6f}")

    print(f"\nТест 2 — Пуассон vs Структ. (cp=1.0):")
    print(f"  Пуассон:  Δw={r_poisson_full['delta_mean']:+.6f}, "
          f"Δstd={r_poisson_full['delta_std']:+.6f}")
    print(f"  Структ.:  Δw={r_struct_full['delta_mean']:+.6f}, "
          f"Δstd={r_struct_full['delta_std']:+.6f}")

    print(f"\nТест 3 — Пуассон vs Структ. (cp=0.2):")
    print(f"  Пуассон:  Δw={r_poisson_sparse['delta_mean']:+.6f}, "
          f"Δstd={r_poisson_sparse['delta_std']:+.6f}")
    print(f"  Структ.:  Δw={r_struct_sparse['delta_mean']:+.6f}, "
          f"Δstd={r_struct_sparse['delta_std']:+.6f}")


if __name__ == "__main__":
    main()