"""Эксперимент 5.1: Parameter sweep — поиск границ работоспособности."""

import torch
import yaml
import copy
import matplotlib.pyplot as plt
from pathlib import Path
from network.acm_snn import ACMSNNNetwork


def run_single(config, duration_ms=6000.0, stim_ms=6000.0, seed=42):
    """Прогнать сеть с заданным конфигом и вернуть метрики."""
    torch.manual_seed(seed)

    net = ACMSNNNetwork(config)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    n_steps = int(duration_ms / dt)
    stim_steps = int(stim_ms / dt)

    # Генерируем вход (как в интеграционном тесте)
    input_spikes = torch.zeros(n_steps, n_input)
    for t in range(n_steps):
        if t < stim_steps:
            pattern_active = torch.randperm(32)[:10]
            input_spikes[t, pattern_active] = 1.0
            if torch.rand(1).item() < 0.1:
                noise_idx = 32 + torch.randint(0, 32, (1,)).item()
                input_spikes[t, noise_idx] = 1.0

    # Запуск
    history = net.run(input_spikes, learn=True)

    # Метрики
    exc_total = history["exc_spikes"].sum().item()
    inh_total = history["inh_spikes"].sum().item()
    e_rate = exc_total / (n_exc * duration_ms / 1000)
    i_rate = inh_total / (n_inh * duration_ms / 1000)
    ca_max = history["ca"].max().item()
    w_start = history["w_eff_mean"][0]
    w_end = history["w_eff_mean"][-1]
    w_delta = w_end - w_start

    return {
        "e_rate": e_rate,
        "i_rate": i_rate,
        "ca_max": ca_max,
        "w_start": w_start,
        "w_end": w_end,
        "w_delta": w_delta,
        "astro_active": ca_max >= config["astrocytes"]["ca_threshold"],
    }


def load_base_config():
    """Загрузить базовый конфиг."""
    config_path = Path("../configs/default_config.yaml")
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sweep_parameter(param_name, values, config_setter):
    """Прогнать sweep для одного параметра."""
    results = []
    base_config = load_base_config()

    for val in values:
        cfg = copy.deepcopy(base_config)
        config_setter(cfg, val)

        print(f"  {param_name} = {val} ... ", end="", flush=True)
        try:
            metrics = run_single(cfg, duration_ms=6000.0, stim_ms=6000.0)
            metrics["param_value"] = val
            results.append(metrics)
            status = "OK" if metrics["e_rate"] > 0 else "SILENT"
            astro = "ASTRO+" if metrics["astro_active"] else "astro-"
            print(f"E={metrics['e_rate']:.1f}Hz  I={metrics['i_rate']:.1f}Hz  "
                  f"Ca={metrics['ca_max']:.3f}  {astro}  [{status}]")
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"param_value": val, "e_rate": 0, "i_rate": 0,
                           "ca_max": 0, "w_delta": 0, "astro_active": False})

    return results


def plot_sweep(param_name, values, results, filename):
    """Построить графики sweep для одного параметра."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle(f'Parameter sweep: {param_name}', fontsize=14)

    e_rates = [r["e_rate"] for r in results]
    i_rates = [r["i_rate"] for r in results]
    ca_maxs = [r["ca_max"] for r in results]
    w_deltas = [r["w_delta"] for r in results]

    # E firing rate
    axes[0, 0].bar(range(len(values)), e_rates, color='#0F6E56', alpha=0.8)
    axes[0, 0].set_xticks(range(len(values)))
    axes[0, 0].set_xticklabels([str(v) for v in values], rotation=45)
    axes[0, 0].set_ylabel('E rate (Hz)')
    axes[0, 0].set_title('Частота спайков E')

    # I firing rate
    axes[0, 1].bar(range(len(values)), i_rates, color='#A32D2D', alpha=0.8)
    axes[0, 1].set_xticks(range(len(values)))
    axes[0, 1].set_xticklabels([str(v) for v in values], rotation=45)
    axes[0, 1].set_ylabel('I rate (Hz)')
    axes[0, 1].set_title('Частота спайков I')

    # Ca²⁺ max
    axes[1, 0].bar(range(len(values)), ca_maxs, color='#534AB7', alpha=0.8)
    axes[1, 0].axhline(y=0.3, color='#A32D2D', linestyle='--', linewidth=1,
                       label='Порог 0.3')
    axes[1, 0].set_xticks(range(len(values)))
    axes[1, 0].set_xticklabels([str(v) for v in values], rotation=45)
    axes[1, 0].set_ylabel('Ca²⁺ max')
    axes[1, 0].set_title('Макс. кальций астроцитов')
    axes[1, 0].legend()

    # w_eff delta
    colors = ['#0F6E56' if d >= 0 else '#A32D2D' for d in w_deltas]
    axes[1, 1].bar(range(len(values)), w_deltas, color=colors, alpha=0.8)
    axes[1, 1].set_xticks(range(len(values)))
    axes[1, 1].set_xticklabels([str(v) for v in values], rotation=45)
    axes[1, 1].set_ylabel('Δw_eff')
    axes[1, 1].set_title('Изменение средних весов')
    axes[1, 1].axhline(y=0, color='gray', linewidth=0.5)

    for ax in axes.flat:
        ax.set_xlabel(param_name)

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.show()
    print(f"  График сохранён: {filename}")


def main():
    print("=" * 60)
    print("ЭКСПЕРИМЕНТ 5.1: Parameter Sweep")
    print("=" * 60)

    # --- Sweep 1: alpha ---
    print("\n[1/4] Sweep: alpha (чувствительность астроцитов)")
    alpha_values = [1, 3, 5, 7, 10, 15, 20]
    alpha_results = sweep_parameter(
        "alpha", alpha_values,
        lambda cfg, v: cfg["astrocytes"].__setitem__("alpha", v)
    )
    plot_sweep("alpha", alpha_values, alpha_results,
               "../results/sweep_alpha.png")

    # --- Sweep 2: learning_rate ---
    print("\n[2/4] Sweep: learning_rate (скорость STDP)")
    lr_values = [0.0001, 0.001, 0.005, 0.01, 0.05]
    lr_results = sweep_parameter(
        "learning_rate", lr_values,
        lambda cfg, v: cfg["stdp"].__setitem__("learning_rate", v)
    )
    plot_sweep("learning_rate", lr_values, lr_results,
               "../results/sweep_lr.png")

    # --- Sweep 3: input w_mean ---
    print("\n[3/4] Sweep: input_w_mean (сила входных синапсов)")
    w_values = [0.5, 1.0, 2.0, 3.0, 5.0]

    def set_input_w(cfg, v):
        # Нужно будет передать в ACMSNNNetwork
        cfg["_override_input_w_mean"] = v

    w_results = sweep_parameter("input_w_mean", w_values, set_input_w)
    plot_sweep("input_w_mean", w_values, w_results,
               "../results/sweep_input_w.png")

    # --- Sweep 4: conn_prob ---
    print("\n[4/4] Sweep: conn_prob (связность E→E)")
    cp_values = [0.05, 0.1, 0.2, 0.3, 0.5]
    cp_results = sweep_parameter(
        "conn_prob", cp_values,
        lambda cfg, v: cfg["architecture"].__setitem__("connection_prob", v)
    )
    plot_sweep("conn_prob", cp_values, cp_results,
               "../results/sweep_conn_prob.png")

    # --- Итоговая сводка ---
    print("\n" + "=" * 60)
    print("СВОДКА PARAMETER SWEEP")
    print("=" * 60)

    for name, values, results in [
        ("alpha", alpha_values, alpha_results),
        ("learning_rate", lr_values, lr_results),
        ("input_w_mean", w_values, w_results),
        ("conn_prob", cp_values, cp_results),
    ]:
        working = [r["param_value"] for r in results if r["e_rate"] > 1]
        astro_on = [r["param_value"] for r in results if r["astro_active"]]
        print(f"\n  {name}:")
        print(f"    Сеть работает:        {working if working else 'НИ ПРИ КАКОМ'}")
        print(f"    Астроциты активны:     {astro_on if astro_on else 'НИ ПРИ КАКОМ'}")


if __name__ == "__main__":
    main()