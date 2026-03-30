"""Эксперимент 5.1v2: Parameter sweep с Пуассоновским входом."""

import torch
import yaml
import copy
import matplotlib.pyplot as plt
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def generate_noisy_input(n_steps, n_input, dt,
                          pattern_rate=50.0, noise_rate=20.0):
    """Пуассоновский вход: паттерн + шум."""
    input_spikes = torch.zeros(n_steps, n_input)
    p_pattern = pattern_rate * dt / 1000
    p_noise = noise_rate * dt / 1000

    for t in range(n_steps):
        input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
        input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()

    return input_spikes


def find_activation_time(ca_history, threshold, dt):
    """Момент первого пересечения порога (в секундах)."""
    for t in range(ca_history.shape[0]):
        if ca_history[t].max().item() >= threshold:
            return t * dt / 1000
    return None


def run_single(config, duration_ms=6000.0, seed=42):
    """Прогнать сеть и вернуть метрики."""
    torch.manual_seed(seed)

    net = ACMSNNNetwork(config)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    n_steps = int(duration_ms / dt)
    input_spikes = generate_noisy_input(n_steps, n_input, dt)

    history = net.run(input_spikes, learn=True)

    exc_total = history["exc_spikes"].sum().item()
    inh_total = history["inh_spikes"].sum().item()
    ca_thr = config["astrocytes"]["ca_threshold"]
    w_base_end = net.syn_exc_exc.w_base.mean().item()
    w_base_start = history["w_eff_mean"][0]  # до модуляции w_eff ≈ w_base

    return {
        "e_rate": exc_total / (n_exc * duration_ms / 1000),
        "i_rate": inh_total / (n_inh * duration_ms / 1000),
        "ca_max": history["ca"].max().item(),
        "w_start": history["w_eff_mean"][0],
        "w_end": history["w_eff_mean"][-1],
        "w_delta": history["w_eff_mean"][-1] - history["w_eff_mean"][0],
        "astro_active": history["ca"].max().item() >= ca_thr,
        "t_activation": find_activation_time(history["ca"], ca_thr, dt),
        "w_base_delta": w_base_end - w_base_start,
    }


def load_base_config():
    config_path = Path("../configs/default_config2.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sweep_parameter(param_name, values, config_setter):
    results = []
    base_config = load_base_config()

    for val in values:
        cfg = copy.deepcopy(base_config)
        config_setter(cfg, val)

        print(f"  {param_name} = {val} ... ", end="", flush=True)
        try:
            metrics = run_single(cfg, duration_ms=6000.0)
            metrics["param_value"] = val
            results.append(metrics)
            status = "OK" if metrics["e_rate"] > 0 else "SILENT"
            astro = "ASTRO+" if metrics["astro_active"] else "astro-"
            t_act = f"t_act={metrics['t_activation']:.1f}s" if metrics["t_activation"] else "no_act"
            print(f"E={metrics['e_rate']:.1f}Hz  I={metrics['i_rate']:.1f}Hz  "
                  f"Ca={metrics['ca_max']:.3f}  dw={metrics['w_delta']:.6f}  "
                  f"{astro}  {t_act}  [{status}]")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"param_value": val, "e_rate": 0, "i_rate": 0,
                           "ca_max": 0, "w_delta": 0, "astro_active": False,
                           "t_activation": None})

    return results


def plot_sweep_v2(param_name, values, results, filename):
    """Графики v2 — с t_activation и w_delta."""
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle(f'Parameter sweep v2: {param_name} (Пуассоновский вход)', fontsize=14)

    e_rates = [r["e_rate"] for r in results]
    i_rates = [r["i_rate"] for r in results]
    ca_maxs = [r["ca_max"] for r in results]
    w_deltas = [r["w_delta"] for r in results]
    t_acts = [r.get("t_activation") for r in results]

    x = range(len(values))
    labels = [str(v) for v in values]

    # E rate
    axes[0, 0].bar(x, e_rates, color='#0F6E56', alpha=0.8)
    axes[0, 0].set_xticks(x); axes[0, 0].set_xticklabels(labels, rotation=45)
    axes[0, 0].set_ylabel('E rate (Hz)'); axes[0, 0].set_title('Частота E')

    # I rate
    axes[0, 1].bar(x, i_rates, color='#A32D2D', alpha=0.8)
    axes[0, 1].set_xticks(x); axes[0, 1].set_xticklabels(labels, rotation=45)
    axes[0, 1].set_ylabel('I rate (Hz)'); axes[0, 1].set_title('Частота I')

    # E/I ratio
    ratios = [e / i if i > 0 else 0 for e, i in zip(e_rates, i_rates)]
    axes[0, 2].bar(x, ratios, color='#BA7517', alpha=0.8)
    axes[0, 2].set_xticks(x); axes[0, 2].set_xticklabels(labels, rotation=45)
    axes[0, 2].set_ylabel('E/I ratio'); axes[0, 2].set_title('Баланс E/I')

    # Ca²⁺ max
    axes[1, 0].bar(x, ca_maxs, color='#534AB7', alpha=0.8)
    axes[1, 0].axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=1, label='Порог')
    axes[1, 0].set_xticks(x); axes[1, 0].set_xticklabels(labels, rotation=45)
    axes[1, 0].set_ylabel('Ca²⁺ max'); axes[1, 0].set_title('Макс. кальций')
    axes[1, 0].legend()

    # t_activation
    t_vals = [t if t is not None else 0 for t in t_acts]
    colors_t = ['#534AB7' if t is not None else '#D3D1C7' for t in t_acts]
    axes[1, 1].bar(x, t_vals, color=colors_t, alpha=0.8)
    axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(labels, rotation=45)
    axes[1, 1].set_ylabel('t (сек)'); axes[1, 1].set_title('Время активации астроцитов')

    # w_delta
    colors_w = ['#0F6E56' if d >= 0 else '#A32D2D' for d in w_deltas]
    axes[1, 2].bar(x, w_deltas, color=colors_w, alpha=0.8)
    axes[1, 2].set_xticks(x); axes[1, 2].set_xticklabels(labels, rotation=45)
    axes[1, 2].set_ylabel('Δw_eff'); axes[1, 2].set_title('Изменение весов')
    axes[1, 2].axhline(y=0, color='gray', linewidth=0.5)

    for ax in axes.flat:
        ax.set_xlabel(param_name)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"  График сохранён: {filename}")


def main():
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 5.1v2: Parameter Sweep (Пуассоновский вход)")
    print("=" * 60)

    # --- Sweep 1: alpha ---
    print("\n[1/4] Sweep: alpha")
    alpha_values = [1, 3, 5, 7, 10, 15, 20]
    alpha_results = sweep_parameter(
        "alpha", alpha_values,
        lambda cfg, v: cfg["astrocytes"].__setitem__("alpha", v)
    )
    plot_sweep_v2("alpha", alpha_values, alpha_results,
                  "../results/sweep_v2_alpha.png")

    # --- Sweep 2: learning_rate ---
    print("\n[2/4] Sweep: learning_rate")
    lr_values = [0.0001, 0.001, 0.005, 0.01, 0.05]
    lr_results = sweep_parameter(
        "learning_rate", lr_values,
        lambda cfg, v: cfg["stdp"].__setitem__("learning_rate", v)
    )
    plot_sweep_v2("learning_rate", lr_values, lr_results,
                  "../results/sweep_v2_lr.png")

    # --- Sweep 3: input w_mean (меняем ОБА входных слоя) ---
    print("\n[3/4] Sweep: input_w_mean (E и I вместе)")

    def set_input_w_both(cfg, v):
        cfg["_override_input_w_mean"] = v
        cfg["_override_input_inh_w_mean"] = v  # <-- и для I тоже

    w_values = [0.5, 1.0, 2.0, 3.0, 5.0]
    w_results = sweep_parameter("input_w_mean", w_values, set_input_w_both)
    plot_sweep_v2("input_w_mean", w_values, w_results,
                  "../results/sweep_v2_input_w.png")

    # --- Sweep 4: conn_prob ---
    print("\n[4/4] Sweep: conn_prob")
    cp_values = [0.05, 0.1, 0.2, 0.3, 0.5]
    cp_results = sweep_parameter(
        "conn_prob", cp_values,
        lambda cfg, v: cfg["architecture"].__setitem__("connection_prob", v)
    )
    plot_sweep_v2("conn_prob", cp_values, cp_results,
                  "../results/sweep_v2_conn_prob.png")

    # --- Сводка ---
    print("\n" + "=" * 60)
    print("СВОДКА v2")
    print("=" * 60)
    for name, values, results in [
        ("alpha", alpha_values, alpha_results),
        ("learning_rate", lr_values, lr_results),
        ("input_w_mean", w_values, w_results),
        ("conn_prob", cp_values, cp_results),
    ]:
        working = [r["param_value"] for r in results if r["e_rate"] > 1]
        astro_on = [r["param_value"] for r in results if r["astro_active"]]
        t_acts = [(r["param_value"], r["t_activation"])
                  for r in results if r["t_activation"] is not None]
        print(f"\n  {name}:")
        print(f"    Сеть работает:       {working if working else 'НИ ПРИ КАКОМ'}")
        print(f"    Астроциты активны:   {astro_on if astro_on else 'НИ ПРИ КАКОМ'}")
        if t_acts:
            print(f"    Время активации:     {t_acts}")


if __name__ == "__main__":
    main()