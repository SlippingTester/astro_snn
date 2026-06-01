"""Канонический эксперимент 5.2v3: ACM-SNN vs SNN baseline.

Сценарий A→B→A→silence (по 10 сек, Пуассон 50 Гц, seed=42), конфиг —
`configs/baseline.yaml`. Из скрипта экспортируется функция
`run_canonical(seed=42) -> dict`, используемая регрессионным тестом.

При запуске как `python experiments/acm_vs_snn.py` — также строит графики
и сохраняет `baseline_metrics.json` в корне репозитория.
"""

import copy
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from network.acm_snn import ACMSNNNetwork
from utils.config import load_config
from utils.device import resolve_device

BASELINE_CFG = ROOT / "configs" / "baseline.yaml"
BASELINE_JSON = ROOT / "baseline_metrics.json"
RESULTS_DIR = ROOT / "results"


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
            input_spikes[t, :32] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, 32:] = (torch.rand(32) < p_noise).float()
        elif phase == 1:
            input_spikes[t, 32:] = (torch.rand(32) < p_pattern).float()
            input_spikes[t, :32] = (torch.rand(32) < p_noise).float()
        # phase >= 3: тишина

    return input_spikes


def run_one_network(config, input_spikes, device=None):
    """Создать сеть из конфига, прогнать вход, вернуть (history, network).

    Если задан `device`, сеть и входы переезжают на это устройство перед
    прогоном; постобработка (за пределами этой функции) остаётся на CPU.
    """
    net = ACMSNNNetwork(config)
    if device is not None:
        net = net.to(device)
        input_spikes = input_spikes.to(device)
    history = net.run(input_spikes, learn=True)
    return history, net


def compute_metrics(history, net, n_exc, n_inh, n_steps, dt):
    """Собрать набор baseline-метрик (только пост-обработка тензоров)."""
    duration_s = n_steps * dt / 1000

    exc_total = history["exc_spikes"].sum().item()
    inh_total = history["inh_spikes"].sum().item()

    ca = history["ca"]  # (n_steps, n_astro)
    ca_per_t = ca.mean(dim=1)
    ca_max = ca_per_t.max().item()

    steady_start = int(25000.0 / dt)
    steady_end = int(30000.0 / dt)
    ca_mean_steady = ca[steady_start:steady_end].mean().item()

    w_eff_history = torch.tensor(history["w_eff_mean"], dtype=torch.float64)
    w_eff_min = w_eff_history.min().item()
    w_eff_max = w_eff_history.max().item()

    mask = net.syn_exc_exc.mask.bool()
    w_base_active = net.syn_exc_exc.w_base[mask]
    w_base_mean = w_base_active.mean().item()
    w_base_std = w_base_active.std(unbiased=True).item()

    return {
        "e_rate_hz": exc_total / (n_exc * duration_s),
        "i_rate_hz": inh_total / (n_inh * duration_s),
        "ca_max": ca_max,
        "ca_mean_steady": ca_mean_steady,
        "w_eff_min": w_eff_min,
        "w_eff_max": w_eff_max,
        "w_eff_amplitude": w_eff_max - w_eff_min,
        "w_base_mean": w_base_mean,
        "w_base_std": w_base_std,
    }


def run_canonical(seed=42, _return_history=False, device=None):
    """Прогнать канонический baseline-эксперимент.

    Parameters
    ----------
    seed : int
        Начальный seed для всех источников рандома.
    _return_history : bool
        Если True — дополнительно вернуть `history` обеих сетей и сами сети
        (используется при построении графиков в main()).
    device : str or None
        Если задан ('cpu' или 'cuda') — override `runtime.device` в конфиге.
        Если None (default) — используется значение из конфига как было.
        Аддитивно: при device=None поведение не меняется.

    Returns
    -------
    dict
        {
          "acm_snn":      {e_rate_hz, i_rate_hz, ca_max, ca_mean_steady,
                           w_eff_min, w_eff_max, w_eff_amplitude,
                           w_base_mean, w_base_std},
          "snn_baseline": {... те же поля ...},
          "wall_time_seconds": float,
        }
    """
    config = load_config(BASELINE_CFG)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]

    # device-override: если передан явный device, перезаписать
    # runtime.device в локальной копии конфига до resolve_device.
    if device is not None:
        config.setdefault("runtime", {})["device"] = device

    device = resolve_device(config.get("runtime", {}).get("device", "auto"))
    print(f"[INFO] Using device: {device}")

    duration_ms = 40000.0
    n_steps = int(duration_ms / dt)
    stim_steps = int(10000.0 / dt)

    # Шаг 1: один и тот же входной поток для обеих сетей
    torch.manual_seed(seed)
    input_spikes = generate_switching_input(n_steps, n_input, dt, stim_steps)

    t_start = time.perf_counter()

    # Шаг 2: ACM-SNN (gamma из конфига = 2.0)
    cfg_acm = copy.deepcopy(config)
    torch.manual_seed(seed)
    hist_acm, net_acm = run_one_network(cfg_acm, input_spikes, device=device)
    metrics_acm = compute_metrics(hist_acm, net_acm, n_exc, n_inh, n_steps, dt)

    # Шаг 3: SNN baseline (единственное отличие — gamma=0)
    cfg_snn = copy.deepcopy(config)
    cfg_snn["astrocytes"]["gamma"] = 0.0
    torch.manual_seed(seed)
    hist_snn, net_snn = run_one_network(cfg_snn, input_spikes, device=device)
    metrics_snn = compute_metrics(hist_snn, net_snn, n_exc, n_inh, n_steps, dt)

    t_end = time.perf_counter()

    result = {
        "acm_snn": metrics_acm,
        "snn_baseline": metrics_snn,
        "wall_time_seconds": round(t_end - t_start, 3),
    }

    if _return_history:
        result["_extra"] = {
            "hist_acm": hist_acm,
            "hist_snn": hist_snn,
            "net_acm": net_acm,
            "net_snn": net_snn,
            "input_spikes": input_spikes,
            "n_steps": n_steps,
            "dt": dt,
        }

    return result


def _file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git_sha():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True
        ).strip()
    except Exception:
        return "unknown"


def save_baseline_json(result, out_path=BASELINE_JSON):
    """Сериализовать результат `run_canonical` в baseline_metrics.json."""
    baseline = {
        "experiment": "baseline_v1_acm_vs_snn",
        "scenario": "pattern_A_10s -> pattern_B_10s -> pattern_A_10s -> silence_10s",
        "input_type": "poisson_50Hz",
        "config_path": "configs/baseline.yaml",
        "config_sha256": _file_sha256(BASELINE_CFG),
        "git_commit": _git_sha(),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "platform": platform.platform(),
        "seed": 42,
        "duration_ms": 40000,
        "n_steps": 400000,
        "wall_time_seconds": result["wall_time_seconds"],
        "metrics": {
            "acm_snn": result["acm_snn"],
            "snn_baseline": result["snn_baseline"],
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2, ensure_ascii=False)
    return out_path


def _print_summary(result):
    print("\n" + "=" * 60)
    print("BASELINE METRICS — ACM-SNN vs SNN")
    print("=" * 60)
    fmt = lambda v: f"{v:>12.6f}" if isinstance(v, float) else f"{v:>12}"
    keys = list(result["acm_snn"].keys())
    print(f"{'metric':<22}{'ACM-SNN':>14}{'SNN baseline':>16}")
    print("-" * 52)
    for k in keys:
        a = result["acm_snn"][k]
        s = result["snn_baseline"][k]
        print(f"{k:<22}{fmt(a)}{fmt(s)}")
    print(f"\nwall_time_seconds: {result['wall_time_seconds']}")


def main():
    """Прогон + сохранение JSON + графики (только при запуске как __main__)."""
    print("=" * 60)
    print("CANONICAL BASELINE EXPERIMENT (acm_vs_snn, configs/baseline.yaml)")
    print("=" * 60)

    result = run_canonical(seed=42, _return_history=True)
    _print_summary(result)

    out = save_baseline_json(result)
    print(f"\nSaved baseline metrics to: {out}")

    # Графики только при __main__-запуске. Если каталога results/ нет —
    # создаём (он gitignored, поэтому в индексе не появится).
    RESULTS_DIR.mkdir(exist_ok=True)
    extra = result["_extra"]
    _plot_all(extra)


def _plot_all(extra):
    """Полный набор графиков из исходного скрипта (визуализация только)."""
    import matplotlib.pyplot as plt
    import numpy as np

    hist_acm = extra["hist_acm"]
    hist_snn = extra["hist_snn"]
    net_acm = extra["net_acm"]
    net_snn = extra["net_snn"]
    n_steps = extra["n_steps"]
    dt = extra["dt"]
    n_exc = net_acm.exc_neurons.n_neurons
    duration_ms = n_steps * dt

    time_ms = [t * dt for t in range(n_steps)]
    phase_lines = [10000, 20000, 30000]

    # Raster plots
    fig1, axes1 = plt.subplots(1, 2, figsize=(16, 4))
    fig1.suptitle("Raster plot: ACM-SNN vs SNN baseline", fontsize=14)
    for col, (hist, label) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)"), (hist_snn, "SNN baseline (γ=0.0)")
    ]):
        sp_t, sp_id = torch.where(hist["exc_spikes"] > 0)
        axes1[col].scatter(sp_t.cpu().numpy() * dt, sp_id.cpu().numpy(),
                           s=0.3, color="#0F6E56", marker="|", linewidths=0.2)
        axes1[col].set_ylabel("Нейрон E")
        axes1[col].set_title(label)
        axes1[col].set_ylim(-1, n_exc)
        axes1[col].set_xlabel("Время (мс)")
        for pl in phase_lines:
            axes1[col].axvline(x=pl, color="gray", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp52_raster.png", dpi=150)
    plt.close(fig1)

    # Ca²⁺
    fig2, axes2 = plt.subplots(1, 2, figsize=(16, 4))
    fig2.suptitle("Кальциевая динамика: ACM-SNN vs SNN baseline", fontsize=14)
    for col, (hist, label, color) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)", "#534AB7"),
        (hist_snn, "SNN baseline (γ=0.0)", "#888780"),
    ]):
        ca = hist["ca"]
        for i in range(ca.shape[1]):
            axes2[col].plot(time_ms, ca[:, i].cpu().numpy(), linewidth=0.8,
                            alpha=0.6, color=color)
        axes2[col].axhline(y=0.3, color="#A32D2D", linestyle="--",
                           linewidth=0.8, label="Порог")
        axes2[col].set_ylabel("Ca²⁺")
        axes2[col].set_title(label)
        axes2[col].set_xlabel("Время (мс)")
        axes2[col].legend(loc="upper right")
        for pl in phase_lines:
            axes2[col].axvline(x=pl, color="gray", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp52_calcium.png", dpi=150)
    plt.close(fig2)

    # w_eff
    fig3, axes3 = plt.subplots(1, 2, figsize=(16, 4))
    fig3.suptitle("Эффективные веса E→E: ACM-SNN vs SNN baseline", fontsize=14)
    for col, (hist, label, color) in enumerate([
        (hist_acm, "ACM-SNN (γ=2.0)", "#534AB7"),
        (hist_snn, "SNN baseline (γ=0.0)", "#888780"),
    ]):
        axes3[col].plot(time_ms, hist["w_eff_mean"], color=color, linewidth=1.2)
        axes3[col].set_ylabel("w_eff (среднее)")
        axes3[col].set_title(label)
        axes3[col].set_xlabel("Время (мс)")
        for pl in phase_lines:
            axes3[col].axvline(x=pl, color="gray", linestyle="--", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp52_weff.png", dpi=150)
    plt.close(fig3)

    # Гистограмма w_base
    fig6, axes6 = plt.subplots(1, 2, figsize=(14, 5))
    fig6.suptitle("Распределение базовых весов E→E после обучения", fontsize=14)
    mask_ee = net_acm.syn_exc_exc.mask.bool()
    w_acm = net_acm.syn_exc_exc.w_base[mask_ee].cpu().numpy()
    w_snn = net_snn.syn_exc_exc.w_base[mask_ee].cpu().numpy()
    w_lo = min(w_acm.min(), w_snn.min())
    w_hi = max(w_acm.max(), w_snn.max())
    bins = np.linspace(w_lo, w_hi, 60)
    axes6[0].hist(w_acm, bins=bins, color="#534AB7", alpha=0.8,
                  edgecolor="white", linewidth=0.3)
    axes6[0].axvline(x=w_acm.mean(), color="#A32D2D", linestyle="--",
                     linewidth=1.5, label=f"среднее: {w_acm.mean():.4f}")
    axes6[0].set_xlabel("w_base"); axes6[0].set_ylabel("Кол-во связей")
    axes6[0].set_title("ACM-SNN (γ=2.0)"); axes6[0].legend()
    axes6[1].hist(w_snn, bins=bins, color="#888780", alpha=0.8,
                  edgecolor="white", linewidth=0.3)
    axes6[1].axvline(x=w_snn.mean(), color="#A32D2D", linestyle="--",
                     linewidth=1.5, label=f"среднее: {w_snn.mean():.4f}")
    axes6[1].set_xlabel("w_base"); axes6[1].set_ylabel("Кол-во связей")
    axes6[1].set_title("SNN baseline (γ=0.0)"); axes6[1].legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "exp52_weight_histogram.png", dpi=150)
    plt.close(fig6)


if __name__ == "__main__":
    main()
