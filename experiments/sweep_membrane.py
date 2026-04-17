"""Sweep по r_membrane: поиск минимального R для работоспособности при Пуассоновском входе."""

import torch
import yaml
import copy
import matplotlib.pyplot as plt
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def generate_poisson_input(n_steps, n_input, dt,
                            pattern_rate=50.0, noise_rate=20.0):
    input_spikes = torch.zeros(n_steps, n_input)
    p_pattern = pattern_rate * dt / 1000
    p_noise = noise_rate * dt / 1000
    for t in range(n_steps):
        input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
        input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()
    return input_spikes


def find_activation_time(ca_history, threshold, dt):
    for t in range(ca_history.shape[0]):
        if ca_history[t].max().item() >= threshold:
            return t * dt / 1000
    return None


def run_single(config, seed=42):
    torch.manual_seed(seed)
    net = ACMSNNNetwork(config)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    n_steps = int(6000.0 / dt)  # 6 секунд стимуляции
    input_spikes = generate_poisson_input(n_steps, n_input, dt)

    history = net.run(input_spikes, learn=True)

    exc_total = history["exc_spikes"].sum().item()
    inh_total = history["inh_spikes"].sum().item()
    ca_thr = config["astrocytes"]["ca_threshold"]

    return {
        "e_rate": exc_total / (n_exc * 6.0),
        "i_rate": inh_total / (n_inh * 6.0),
        "ca_max": history["ca"].max().item(),
        "w_delta": history["w_eff_mean"][-1] - history["w_eff_mean"][0],
        "astro_active": history["ca"].max().item() >= ca_thr,
        "t_activation": find_activation_time(history["ca"], ca_thr, dt),
    }


def main():
    config_path = Path("../configs/default_config2.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        base_config = yaml.safe_load(f)

    # Диапазон R: от 1 до 100
    #r_values = [2, 5, 10, 20, 30, 40, 50, 60, 80, 100]
    r_values = [150, 200, 300, 400, 500, 600, 700, 800, 900, 1000]

    print("=" * 60)
    print("SWEEP: r_membrane (Пуассоновский вход 50/20 Гц)")
    print("=" * 60)

    results = []
    for r_val in r_values:
        cfg = copy.deepcopy(base_config)
        # E получает R, I получает R/2
        cfg["neurons"]["excitatory"]["r_membrane"] = float(r_val)
        cfg["neurons"]["inhibitory"]["r_membrane"] = float(r_val / 2)

        print(f"  R_exc={r_val}, R_inh={r_val/2:.0f} ... ", end="", flush=True)
        try:
            m = run_single(cfg)
            m["r_value"] = r_val
            results.append(m)
            status = "OK" if m["e_rate"] > 0 else "SILENT"
            astro = "ASTRO+" if m["astro_active"] else "astro-"
            t_act = f"t_act={m['t_activation']:.1f}s" if m["t_activation"] else "no_act"
            print(f"E={m['e_rate']:.1f}Hz  I={m['i_rate']:.1f}Hz  "
                  f"Ca={m['ca_max']:.3f}  {astro}  {t_act}  [{status}]")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"r_value": r_val, "e_rate": 0, "i_rate": 0,
                           "ca_max": 0, "w_delta": 0, "astro_active": False,
                           "t_activation": None})

    # --- Графики ---
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle('Sweep: r_membrane (Пуассоновский вход 50/20 Гц)', fontsize=14)

    x = range(len(r_values))
    labels = [str(v) for v in r_values]

    e_rates = [r["e_rate"] for r in results]
    i_rates = [r["i_rate"] for r in results]
    ca_maxs = [r["ca_max"] for r in results]
    t_acts = [r.get("t_activation") for r in results]
    w_deltas = [r["w_delta"] for r in results]
    ratios = [e / i if i > 0 else 0 for e, i in zip(e_rates, i_rates)]

    axes[0, 0].bar(x, e_rates, color='#0F6E56', alpha=0.8)
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(labels)
    axes[0, 0].set_ylabel('E rate (Hz)'); axes[0, 0].set_title('Частота E')

    axes[0, 1].bar(x, i_rates, color='#A32D2D', alpha=0.8)
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(labels)
    axes[0, 1].set_ylabel('I rate (Hz)'); axes[0, 1].set_title('Частота I')

    axes[0, 2].bar(x, ratios, color='#BA7517', alpha=0.8)
    axes[0, 2].set_xticks(x); axes[0, 2].set_xticklabels(labels)
    axes[0, 2].set_ylabel('E/I ratio'); axes[0, 2].set_title('Баланс E/I')

    axes[1, 0].bar(x, ca_maxs, color='#534AB7', alpha=0.8)
    axes[1, 0].axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=1, label='Порог')
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(labels)
    axes[1, 0].set_ylabel('Ca²⁺ max'); axes[1, 0].set_title('Макс. кальций')
    axes[1, 0].legend()

    t_vals = [t if t is not None else 0 for t in t_acts]
    colors_t = ['#534AB7' if t is not None else '#D3D1C7' for t in t_acts]
    axes[1, 1].bar(x, t_vals, color=colors_t, alpha=0.8)
    axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(labels)
    axes[1, 1].set_ylabel('t (сек)'); axes[1, 1].set_title('Время активации')

    colors_w = ['#0F6E56' if d >= 0 else '#A32D2D' for d in w_deltas]
    axes[1, 2].bar(x, w_deltas, color=colors_w, alpha=0.8)
    axes[1, 2].set_xticks(x); axes[1, 2].set_xticklabels(labels)
    axes[1, 2].set_ylabel('Δw_eff'); axes[1, 2].set_title('Изменение весов')
    axes[1, 2].axhline(y=0, color='gray', linewidth=0.5)

    for ax in axes.flat:
        ax.set_xlabel('r_membrane (E)')

    plt.tight_layout()
    plt.savefig('../results/sweep_r_membrane_extra_high.png', dpi=150)
    plt.show()

    # --- Сводка ---
    print("\n" + "=" * 60)
    working = [r["r_value"] for r in results if r["e_rate"] > 1]
    astro_on = [r["r_value"] for r in results if r["astro_active"]]
    print(f"  Сеть работает при R_exc:       {working if working else 'НИ ПРИ КАКОМ'}")
    print(f"  Астроциты активны при R_exc:   {astro_on if astro_on else 'НИ ПРИ КАКОМ'}")
    if working:
        print(f"  Минимальный R для работы:      {min(working)}")
    if astro_on:
        print(f"  Минимальный R для астроцитов:  {min(astro_on)}")


if __name__ == "__main__":
    main()