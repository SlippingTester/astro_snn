"""Эксперимент 5.2 v2: ACM-SNN vs SNN — переключение паттернов."""

import torch
import yaml
import copy
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def generate_switching_input(n_steps, n_input, dt, stim_steps_per_pattern):
    """A(0–31) → B(0–31 другой) → A → тишина.

    Паттерн A: нейроны 0–31 активны (50 Гц)
    Паттерн B: нейроны 32–63 активны (50 Гц)
    """
    input_spikes = torch.zeros(n_steps, n_input)
    p_pattern = 50.0 * dt / 1000
    p_noise = 10.0 * dt / 1000  # лёгкий фон

    for t in range(n_steps):
        phase = t // stim_steps_per_pattern

        if phase == 0 or phase == 2:
            # Паттерн A: нейроны 0–31
            input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
            # Лёгкий шум на остальных
            input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()
        elif phase == 1:
            # Паттерн B: нейроны 32–63
            input_spikes[t, 32:] = (torch.rand(32) < p_pattern).float()
            # Лёгкий шум на первых
            input_spikes[t, :32] = (torch.rand(32) < p_noise).float()
        # phase >= 3: тишина

    return input_spikes


def run_experiment(config, input_spikes, label):
    net = ACMSNNNetwork(config)
    dt = config["simulation"]["dt"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    history = net.run(input_spikes, learn=True)

    n_steps = input_spikes.shape[0]
    duration_s = n_steps * dt / 1000

    exc_total = history["exc_spikes"].sum().item()
    inh_total = history["inh_spikes"].sum().item()

    metrics = {
        "label": label,
        "e_rate": exc_total / (n_exc * duration_s),
        "i_rate": inh_total / (n_inh * duration_s),
        "ca_max": history["ca"].max().item(),
        "w_eff_start": history["w_eff_mean"][0],
        "w_eff_end": history["w_eff_mean"][-1],
        "w_base_end": net.syn_exc_exc.w_base.mean().item(),
        "w_base_tensor": net.syn_exc_exc.w_base.detach().clone(),
        "domain_map": net.astrocytes.domain_map.clone(),
    }

    print(f"\n  [{label}]")
    print(f"  E rate:     {metrics['e_rate']:.1f} Гц")
    print(f"  I rate:     {metrics['i_rate']:.1f} Гц")
    print(f"  Ca²⁺ max:   {metrics['ca_max']:.4f}")
    print(f"  w_eff:      {metrics['w_eff_start']:.4f} → {metrics['w_eff_end']:.4f}")
    print(f"  w_base:     {metrics['w_base_end']:.6f}")

    return history, metrics, net


def compute_domain_rates(exc_spikes, domain_map, n_astrocytes, dt, window_ms=500):
    """Частота спайков по доменам по времени."""
    n_steps = exc_spikes.shape[0]
    window = int(window_ms / dt)
    n_windows = n_steps // window

    domain_rates = torch.zeros(n_windows, n_astrocytes)
    for w in range(n_windows):
        chunk = exc_spikes[w * window:(w + 1) * window]  # (window, n_exc)
        total_spikes = chunk.sum(dim=0)  # (n_exc,)
        for d in range(n_astrocytes):
            mask = (domain_map == d)
            n_neurons = mask.sum().item()
            if n_neurons > 0:
                domain_rates[w, d] = total_spikes[mask].sum() / (n_neurons * window_ms / 1000)

    return domain_rates


def main():
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 5.2 v3: ACM-SNN vs SNN (переключение паттернов), Dynamic Gap, Сигмоида")
    print("=" * 60)

    config_path = Path("../configs/default_config2.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)
    base_config["_override_input_conn_prob"] = 0.8
    base_config["astrocytes"]["use_sigmoid"] = True
    dt = base_config["simulation"]["dt"]
    n_input = base_config["architecture"]["n_input"]
    n_exc = base_config["architecture"]["n_excitatory"]

    # 10 сек на фазу × 4 фазы = 40 сек
    duration_ms = 40000.0
    n_steps = int(duration_ms / dt)
    stim_steps = int(10000.0 / dt)

    torch.manual_seed(42)
    input_spikes = generate_switching_input(n_steps, n_input, dt, stim_steps)

    print(f"Сценарий: A(0–10с) → B(10–20с) → A(20–30с) → тишина(30–40с)")
    print(f"Паттерн A: нейроны 0–31,  Паттерн B: нейроны 32–63")
    print(f"Входных спайков: {input_spikes.sum().item():.0f}")

    # === ACM-SNN ===
    print("\n--- ACM-SNN (gamma=2.0) ---")
    torch.manual_seed(42)
    cfg_acm = copy.deepcopy(base_config)
    cfg_acm["astrocytes"]["gamma"] = 2.0
    cfg_acm["astrocytes"]["gap_junction"]["dynamic_gap"] = True
    hist_acm, met_acm, net_acm = run_experiment(cfg_acm, input_spikes, "ACM-SNN")

    # === SNN baseline ===
    print("\n--- SNN baseline (gamma=0.0) ---")
    torch.manual_seed(42)
    cfg_snn = copy.deepcopy(base_config)
    cfg_snn["astrocytes"]["gamma"] = 0.0
    cfg_snn["astrocytes"]["gap_junction"]["dynamic_gap"] = True
    hist_snn, met_snn, net_snn = run_experiment(cfg_snn, input_spikes, "SNN baseline")

    # === Частота по доменам ===
    n_astro = net_acm.astrocytes.n_astrocytes
    domain_map = met_acm["domain_map"]
    domain_rates_acm = compute_domain_rates(hist_acm["exc_spikes"], domain_map, n_astro, dt)
    domain_rates_snn = compute_domain_rates(hist_snn["exc_spikes"], domain_map, n_astro, dt)

    # === ВИЗУАЛИЗАЦИЯ 1: Основное сравнение (5 строк × 2 столбца) ===
    time_ms = [t * dt for t in range(n_steps)]
    phase_lines = [10000, 20000, 30000]
    phase_labels = ['A', 'B', 'A', '∅']

    # === ГРАФИК 1: Raster plots ===
    fig1, axes1 = plt.subplots(1, 2, figsize=(16, 4))
    fig1.suptitle('Raster plot: ACM-SNN vs SNN baseline', fontsize=14)

    for col, (hist, label) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)"), (hist_snn, "SNN baseline (γ=0.0)")
    ]):
        sp_t, sp_id = torch.where(hist["exc_spikes"] > 0)
        axes1[col].scatter(sp_t.numpy() * dt, sp_id.numpy(),
                           s=0.3, color='#0F6E56', marker='|', linewidths=0.2)
        axes1[col].set_ylabel('Нейрон E')
        axes1[col].set_title(label)
        axes1[col].set_ylim(-1, n_exc)
        axes1[col].set_xlabel('Время (мс)')
        for pl in phase_lines:
            axes1[col].axvline(x=pl, color='gray', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('../results/exp52_raster.png', dpi=150)
    plt.show()

    # === ГРАФИК 2: Ca²⁺ ===
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 4))
    fig2.suptitle('Кальциевая динамика: ACM-SNN vs SNN baseline', fontsize=14)

    for col, (hist, label, color) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)", '#534AB7'),
        (hist_snn, "SNN baseline (γ=0.0)", '#888780'),
    ]):
        ca = hist["ca"]
        for i in range(ca.shape[1]):
            axes2[col].plot(time_ms, ca[:, i].numpy(), linewidth=0.8,
                            alpha=0.6, color=color)
        axes2[col].axhline(y=0.3, color='#A32D2D', linestyle='--',
                           linewidth=0.8, label='Порог')
        axes2[col].set_ylabel('Ca²⁺')
        axes2[col].set_title(label)
        axes2[col].set_xlabel('Время (мс)')
        axes2[col].legend(loc='upper right')
        for pl in phase_lines:
            axes2[col].axvline(x=pl, color='gray', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('../results/exp52_calcium.png', dpi=150)
    plt.show()

    # === ГРАФИК 3: w_eff ===
    fig3, axes3 = plt.subplots(1, 2, figsize=(16, 4))
    fig3.suptitle('Эффективные веса E→E: ACM-SNN vs SNN baseline', fontsize=14)

    for col, (hist, label, color) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)", '#534AB7'),
        (hist_snn, "SNN baseline (γ=0.0)", '#888780'),
    ]):
        axes3[col].plot(time_ms, hist["w_eff_mean"], color=color, linewidth=1.2)
        axes3[col].set_ylabel('w_eff (среднее)')
        axes3[col].set_title(label)
        axes3[col].set_xlabel('Время (мс)')
        for pl in phase_lines:
            axes3[col].axvline(x=pl, color='gray', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('../results/exp52_weff.png', dpi=150)
    plt.show()

    # === ГРАФИК 4: Частота E (скользящее среднее) ===
    fig4, axes4 = plt.subplots(1, 2, figsize=(16, 4))
    fig4.suptitle('Частота спайков E: ACM-SNN vs SNN baseline', fontsize=14)

    window = 500
    for col, (hist, label) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)"), (hist_snn, "SNN baseline (γ=0.0)")
    ]):
        exc_rate_t = hist["exc_spikes"].sum(dim=1).numpy()
        if len(exc_rate_t) >= window:
            kernel = torch.ones(window) / window
            smooth = torch.nn.functional.conv1d(
                torch.tensor(exc_rate_t).float().unsqueeze(0).unsqueeze(0),
                kernel.unsqueeze(0).unsqueeze(0),
                padding=window // 2
            ).squeeze().numpy()[:n_steps]
            axes4[col].plot(time_ms, smooth, color='#0F6E56', linewidth=1)
        axes4[col].set_ylabel('Спайков/шаг')
        axes4[col].set_title(label)
        axes4[col].set_xlabel('Время (мс)')
        for pl in phase_lines:
            axes4[col].axvline(x=pl, color='gray', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('../results/exp52_firing_rate.png', dpi=150)
    plt.show()

    # === ГРАФИК 5: Heatmap частоты по доменам ===
    fig5, axes5 = plt.subplots(1, 2, figsize=(16, 5))
    fig5.suptitle('Частота спайков по доменам: ACM-SNN vs SNN baseline', fontsize=14)

    for col, (dr, label) in enumerate([
        (domain_rates_acm, "ACM-SNN (γ=2.0)"),
        (domain_rates_snn, "SNN baseline (γ=0.0)"),
    ]):
        im = axes5[col].imshow(dr.T.numpy(), aspect='auto', cmap='viridis',
                               extent=[0, duration_ms, n_astro - 0.5, -0.5],
                               interpolation='nearest')
        axes5[col].set_ylabel('Домен (астроцит)')
        axes5[col].set_xlabel('Время (мс)')
        axes5[col].set_title(label)
        plt.colorbar(im, ax=axes5[col], label='Гц')
        for pl in phase_lines:
            axes5[col].axvline(x=pl, color='white', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    plt.savefig('../results/exp52_domain_heatmap.png', dpi=150)
    plt.show()

    # === ГРАФИК 6: Гистограмма w_base ===
    fig6, axes6 = plt.subplots(1, 2, figsize=(14, 5))
    fig6.suptitle('Распределение базовых весов E→E после обучения', fontsize=14)

    mask_ee = net_acm.syn_exc_exc.mask.bool()
    w_acm = met_acm["w_base_tensor"][mask_ee].numpy()
    w_snn = met_snn["w_base_tensor"][mask_ee].numpy()

    w_lo = min(w_acm.min(), w_snn.min())
    w_hi = max(w_acm.max(), w_snn.max())
    bins = np.linspace(w_lo, w_hi, 60)

    axes6[0].hist(w_acm, bins=bins, color='#534AB7', alpha=0.8,
                  edgecolor='white', linewidth=0.3)
    axes6[0].axvline(x=w_acm.mean(), color='#A32D2D', linestyle='--',
                     linewidth=1.5, label=f'среднее: {w_acm.mean():.4f}')
    axes6[0].set_xlabel('w_base');
    axes6[0].set_ylabel('Кол-во связей')
    axes6[0].set_title('ACM-SNN (γ=2.0)');
    axes6[0].legend()

    axes6[1].hist(w_snn, bins=bins, color='#888780', alpha=0.8,
                  edgecolor='white', linewidth=0.3)
    axes6[1].axvline(x=w_snn.mean(), color='#A32D2D', linestyle='--',
                     linewidth=1.5, label=f'среднее: {w_snn.mean():.4f}')
    axes6[1].set_xlabel('w_base');
    axes6[1].set_ylabel('Кол-во связей')
    axes6[1].set_title('SNN baseline (γ=0.0)');
    axes6[1].legend()

    y_max = max(axes6[0].get_ylim()[1], axes6[1].get_ylim()[1])
    axes6[0].set_ylim(0, y_max);
    axes6[1].set_ylim(0, y_max)

    plt.tight_layout()
    plt.savefig('../results/exp52_weight_histogram.png', dpi=150)
    plt.show()

    # === ГРАФИК 7: w_base по доменам ===
    fig7, axes7 = plt.subplots(1, 2, figsize=(14, 5))
    fig7.suptitle('Средний w_base по доменам астроцитов', fontsize=14)

    for col, (met, net, label, color) in enumerate([
        (met_acm, net_acm, "ACM-SNN (γ=2.0)", '#534AB7'),
        (met_snn, net_snn, "SNN baseline (γ=0.0)", '#888780'),
    ]):
        w_tensor = met["w_base_tensor"]
        domain_w = []
        for d in range(n_astro):
            neurons_in_domain = (domain_map == d)
            w_domain = w_tensor[neurons_in_domain][:, neurons_in_domain]
            mask_d = net.syn_exc_exc.mask[neurons_in_domain][:, neurons_in_domain].bool()
            if mask_d.sum() > 0:
                domain_w.append(w_domain[mask_d].mean().item())
            else:
                domain_w.append(0.0)

        axes7[col].bar(range(n_astro), domain_w, color=color, alpha=0.8)
        axes7[col].axhline(y=0.5, color='#A32D2D', linestyle='--',
                           linewidth=0.8, label='Начальное (0.5)')
        axes7[col].set_xlabel('Домен (астроцит)')
        axes7[col].set_ylabel('Средний w_base')
        axes7[col].set_title(label)
        axes7[col].legend()

    plt.tight_layout()
    plt.savefig('../results/exp52_domain_weights.png', dpi=150)
    plt.show()
    # === Сводная таблица ===
    print("\n" + "=" * 60)
    print("СРАВНЕНИЕ ACM-SNN vs SNN")
    print("=" * 60)
    print(f"{'Метрика':<20} {'ACM-SNN':>15} {'SNN baseline':>15} {'Δ':>10}")
    print("-" * 62)
    for key, name in [
        ("e_rate", "E rate (Гц)"),
        ("i_rate", "I rate (Гц)"),
        ("ca_max", "Ca²⁺ max"),
        ("w_eff_end", "w_eff конец"),
        ("w_base_end", "w_base конец"),
    ]:
        va = met_acm[key]; vs = met_snn[key]; d = va - vs
        print(f"{name:<20} {va:>15.4f} {vs:>15.4f} {d:>+10.4f}")

    print(f"\n  Статистика w_base:")
    print(f"  {'':20} {'ACM-SNN':>12} {'SNN':>12}")
    print(f"  {'Среднее':<20} {w_acm.mean():>12.6f} {w_snn.mean():>12.6f}")
    print(f"  {'Стд. откл.':<20} {w_acm.std():>12.6f} {w_snn.std():>12.6f}")
    print(f"  {'Минимум':<20} {w_acm.min():>12.6f} {w_snn.min():>12.6f}")
    print(f"  {'Максимум':<20} {w_acm.max():>12.6f} {w_snn.max():>12.6f}")


if __name__ == "__main__":
    main()