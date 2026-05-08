"""Задача 4.4 v2: Интеграционный тест — два режима входа."""

import torch
import matplotlib.pyplot as plt
from network.acm_snn import ACMSNNNetwork


def generate_deterministic_input(n_steps, n_input, stim_steps, n_active=10):
    """Детерминированный вход: ровно n_active из 32 на каждом шаге."""
    input_spikes = torch.zeros(n_steps, n_input)
    for t in range(n_steps):
        if t < stim_steps:
            pattern_active = torch.randperm(32)[:n_active]
            input_spikes[t, pattern_active] = 1.0
            if torch.rand(1).item() < 0.1:
                noise_idx = 32 + torch.randint(0, 32, (1,)).item()
                input_spikes[t, noise_idx] = 1.0
    return input_spikes


def generate_poisson_input(n_steps, n_input, stim_steps, dt,
                            pattern_rate=50.0, noise_rate=20.0):
    """Пуассоновский вход: каждый нейрон спайкует независимо."""
    input_spikes = torch.zeros(n_steps, n_input)
    p_pattern = pattern_rate * dt / 1000
    p_noise = noise_rate * dt / 1000
    for t in range(n_steps):
        if t < stim_steps:
            input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()
    return input_spikes


def run_and_analyze(net, input_spikes, dt, n_exc, n_inh, title, ax_row):
    """Прогнать сеть и построить графики в заданной строке осей."""
    history = net.run(input_spikes, learn=True)

    n_steps = input_spikes.shape[0]
    duration_ms = n_steps * dt
    exc_spikes = history["exc_spikes"]
    inh_spikes = history["inh_spikes"]
    ca = history["ca"]
    w_eff_mean = history["w_eff_mean"]

    total_exc = exc_spikes.sum().item()
    total_inh = inh_spikes.sum().item()
    e_rate = total_exc / (n_exc * duration_ms / 1000)
    i_rate = total_inh / (n_inh * duration_ms / 1000)

    print(f"\n  [{title}]")
    print(f"  Спайков E: {total_exc:.0f} ({e_rate:.1f} Гц)")
    print(f"  Спайков I: {total_inh:.0f} ({i_rate:.1f} Гц)")
    print(f"  Ca²⁺ макс: {ca.max().item():.4f}")
    print(f"  w_eff: {w_eff_mean[0]:.4f} → {w_eff_mean[-1]:.4f}")

    time_ms = [t * dt for t in range(n_steps)]

    # Raster plot
    spike_t, spike_id = torch.where(exc_spikes > 0)
    ax_row[0].scatter(spike_t.numpy() * dt, spike_id.numpy(),
                      s=0.5, color='#0F6E56', marker='|', linewidths=0.3)
    ax_row[0].set_ylabel('Нейрон E')
    ax_row[0].set_title(f'{title}: raster plot E')
    ax_row[0].set_ylim(-1, n_exc)

    # Ca²⁺
    for i in range(ca.shape[1]):
        ax_row[1].plot(time_ms, ca[:, i].numpy(), linewidth=0.8, alpha=0.7)
    ax_row[1].axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=0.8)
    ax_row[1].set_ylabel('Ca²⁺')
    ax_row[1].set_title(f'{title}: кальций')

    # w_eff
    ax_row[2].plot(time_ms, w_eff_mean, color='#534AB7', linewidth=1)
    ax_row[2].set_ylabel('w_eff')
    ax_row[2].set_title(f'{title}: средние веса E→E')

    return {
        "e_rate": e_rate, "i_rate": i_rate,
        "ca_max": ca.max().item(),
        "w_start": w_eff_mean[0], "w_end": w_eff_mean[-1],
    }


def test_full_network(tmp_path):
    print("=" * 60)
    print("ИНТЕГРАЦИОННЫЙ ТЕСТ v2: два режима входа")
    print("=" * 60)

    net = ACMSNNNetwork()
    cfg = net.config
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    dt = cfg["simulation"]["dt"]

    print(f"Сеть: {n_input} вход, {n_exc} E, {n_inh} I")
    print(f"E→E связей: {net.syn_exc_exc.mask.sum().item():.0f}")
    print(f"Аутапсы: {net.syn_exc_exc.mask.diagonal().sum().item():.0f}")

    duration_ms = 12000.0  # 12 сек: 6 стимуляция + 6 тишина
    n_steps = int(duration_ms / dt)
    stim_steps = int(6000.0 / dt)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    # === Прогон 1: Детерминированный вход ===
    print("\n--- Прогон 1: Детерминированный вход (10 из 32) ---")
    torch.manual_seed(42)
    input_det = generate_deterministic_input(n_steps, n_input, stim_steps)
    print(f"  Входных спайков: {input_det.sum().item():.0f}")
    result_det = run_and_analyze(net, input_det, dt, n_exc, n_inh,
                                  "Детерминированный", axes[0])

    # === Прогон 2: Пуассоновский вход ===
    print("\n--- Прогон 2: Пуассоновский вход (50/20 Гц) ---")
    torch.manual_seed(42)
    input_poisson = generate_poisson_input(n_steps, n_input, stim_steps, dt)
    print(f"  Входных спайков: {input_poisson.sum().item():.0f}")
    result_pois = run_and_analyze(net, input_poisson, dt, n_exc, n_inh,
                                   "Пуассоновский", axes[1])

    axes[1][0].set_xlabel('Время (мс)')
    axes[1][1].set_xlabel('Время (мс)')
    axes[1][2].set_xlabel('Время (мс)')

    plt.tight_layout()
    fig.savefig(tmp_path / "test6_full_network.png", dpi=150)
    plt.close(fig)

    # === Проверки ===
    assert result_det["e_rate"] > 0 or result_pois["e_rate"] > 0, \
        "Сеть молчит на обоих входах!"

    print("\n" + "=" * 60)
    print("ИНТЕГРАЦИОННЫЙ ТЕСТ v2 ЗАВЕРШЁН")
    print("=" * 60)


if __name__ == "__main__":
    test_full_network()