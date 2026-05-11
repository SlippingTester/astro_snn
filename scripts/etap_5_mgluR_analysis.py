"""Анализ mGluR-кинетики на canonical-сценарии (Этап 5, шаг B4).

Прогоняет тот же 40-секундный сценарий A→B→A→silence, что используется
в `experiments/acm_vs_snn.py`, но дополнительно собирает траекторию
``a_astro`` (которой нет в `net.run()` history) и метит фазы через
`set_phase()`. Результат — четыре графика в `results/etap_5_mgluR/`,
показывающие качественные эффекты mGluR-каскада: гистерезис в фазовой
плоскости (Ca²⁺, a_astro), задержку отклика w_eff на onset фазы,
изменения растровой картины спайков по доменам.

Запуск:
    .venv/Scripts/python scripts/etap_5_mgluR_analysis.py

Время прогона: ~25–50 минут на CPU (как canonical baseline).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Кириллица и греческие буквы в логах при cp1251 на Windows ломают stdout.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.acm_vs_snn import generate_switching_input, BASELINE_CFG
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


OUT_DIR = ROOT / "results" / "etap_5_mgluR"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Названия фаз (в том же порядке, что в generate_switching_input).
PHASES = ["pattern_A", "pattern_B", "pattern_A", "silence"]


def run_with_a_astro_history(net, input_spikes, stim_steps, dt):
    """Прогнать сеть, записывая полную историю Ca²⁺/a_astro/w_eff и спайков.

    Помечает начало каждой фазы через `set_phase()`. В отличие от
    `net.run()` не аллоцирует историю voltage — она здесь не нужна.
    """
    n_steps = input_spikes.shape[0]
    n_astro = net.astrocytes.n_astrocytes
    n_exc = net.n_exc

    net.reset()

    ca_hist = torch.zeros(n_steps, n_astro)
    a_hist = torch.zeros(n_steps, n_astro)
    weff_hist = torch.zeros(n_steps)
    spikes_hist = torch.zeros(n_steps, n_exc, dtype=torch.bool)
    phase_onsets: dict[str, int] = {}
    total_inh_spikes = 0

    last_phase = None
    for t in range(n_steps):
        phase_idx = min(t // stim_steps, len(PHASES) - 1)
        phase_name = PHASES[phase_idx]
        if phase_name != last_phase:
            net.set_phase(phase_name)
            # Запоминаем именно первый раз — для PSTH вокруг pattern_A нужен
            # первый onset, а не повтор.
            if phase_name not in phase_onsets:
                phase_onsets[phase_name] = t
            last_phase = phase_name

        result = net.step(input_spikes[t], learn=True)
        ca_hist[t] = net.astrocytes.ca
        a_hist[t] = net.astrocytes.a_astro
        weff_hist[t] = net.syn_exc_exc.w_eff.mean()
        spikes_hist[t] = result["exc_spikes"].bool()
        total_inh_spikes += int(result["inh_spikes"].sum().item())

        if t % 50000 == 0:
            print(f"  step {t}/{n_steps}  phase={phase_name}")

    return {
        "ca": ca_hist,
        "a_astro": a_hist,
        "w_eff_mean": weff_hist,
        "exc_spikes": spikes_hist,
        "phase_onsets": phase_onsets,
        "total_inh_spikes": total_inh_spikes,
        "dt": dt,
    }


def plot_raster_by_domain(history, domain_map, out_path):
    """Растер с сортировкой нейронов по доменам астроцитов."""
    spikes = history["exc_spikes"]
    dt = history["dt"]
    n_steps, n_exc = spikes.shape

    order = torch.argsort(domain_map)
    spikes_sorted = spikes[:, order]
    domains_sorted = domain_map[order].numpy()

    times, neurons = torch.where(spikes_sorted)
    if times.numel() == 0:
        fig, ax = plt.subplots(figsize=(14, 6))
        ax.text(0.5, 0.5, "(no spikes)", ha="center", va="center")
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        return

    fig, ax = plt.subplots(figsize=(14, 6))
    colours = domains_sorted[neurons.numpy()]
    sc = ax.scatter(
        times.numpy() * dt / 1000.0,
        neurons.numpy(),
        c=colours,
        cmap="tab20",
        s=0.4,
        marker="|",
        linewidths=0.3,
    )
    fig.colorbar(sc, ax=ax, label="индекс домена астроцита")

    # Вертикальные линии — границы фаз.
    for phase, onset in history["phase_onsets"].items():
        ax.axvline(onset * dt / 1000.0, color="black", linestyle="--",
                   linewidth=0.7, alpha=0.6)
        ax.text(onset * dt / 1000.0 + 0.05, n_exc * 0.97, phase,
                fontsize=9, alpha=0.7)

    ax.set_xlabel("Время (с)")
    ax.set_ylabel("Нейрон E (отсортирован по домену)")
    ax.set_title("Reordered raster: ACM-SNN с mGluR (canonical 40 s)")
    ax.set_ylim(-1, n_exc)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_phase_portrait(x, y, out_path, x_label, y_label, title):
    """Фазовый портрет с цветовой кодировкой по времени."""
    n = min(len(x), len(y))
    # Прореживание для разумного PNG: 400000 точек избыточны.
    stride = max(1, n // 4000)
    xs = x[:n:stride].numpy()
    ys = y[:n:stride].numpy()
    colours = np.arange(len(xs))

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(xs, ys, "-", linewidth=0.4, alpha=0.4, color="grey")
    sc = ax.scatter(xs, ys, c=colours, cmap="viridis", s=8)
    fig.colorbar(sc, ax=ax, label="время (прореженный шаг)")
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def plot_psth_around_onset(
    history, onset_step, window_pre_ms, window_post_ms, bin_size_ms,
    out_path, label,
):
    """PSTH спайков и средний w_eff в окне вокруг события."""
    dt = history["dt"]
    spikes = history["exc_spikes"]
    weff = history["w_eff_mean"]
    n_exc = spikes.shape[1]

    pre_steps = int(window_pre_ms / dt)
    post_steps = int(window_post_ms / dt)
    bin_steps = int(bin_size_ms / dt)

    start = max(0, onset_step - pre_steps)
    end = min(spikes.shape[0], onset_step + post_steps)
    spikes_window = spikes[start:end]
    weff_window = weff[start:end]

    n_bins = spikes_window.shape[0] // bin_steps
    spike_counts = spikes_window[: n_bins * bin_steps].reshape(
        n_bins, bin_steps, n_exc
    ).sum(dim=(1, 2))
    rate_hz = spike_counts.float() / (bin_steps * dt / 1000.0 * n_exc)

    times_bin = (
        torch.arange(n_bins) * bin_size_ms - (onset_step - start) * dt
    ) / 1000.0  # сек, относительно onset

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True)

    ax1.bar(times_bin.numpy(), rate_hz.numpy(),
            width=bin_size_ms / 1000.0 * 0.95,
            color="#534AB7", alpha=0.85)
    ax1.axvline(0.0, color="#A32D2D", linestyle="--", linewidth=1.0,
                label="onset")
    ax1.set_ylabel("Частота E-спайков (Гц)")
    ax1.legend(loc="upper right")
    ax1.set_title(f"PSTH вокруг {label}")

    times_step = (
        torch.arange(weff_window.shape[0]) - (onset_step - start)
    ) * dt / 1000.0
    ax2.plot(times_step.numpy(), weff_window.numpy(),
             color="#0F6E56", linewidth=1.2)
    ax2.axvline(0.0, color="#A32D2D", linestyle="--", linewidth=1.0)
    ax2.set_xlabel("Время относительно onset (с)")
    ax2.set_ylabel("Средний w_eff")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def compute_canonical_metrics(history: dict, net, n_exc: int, n_inh: int,
                              n_steps: int, dt: float,
                              tau_decay_ms_used: float,
                              tau_rise_ms_used: float) -> dict:
    """Агрегированные метрики канонического 40-секундного прогона.

    Используется в Этапе 5.1 для tau_decay-sweep. Метрика
    ``interference_A_to_B`` — среднее ``a_astro`` по астроцитам в окне
    [10 с, 12 с), т.е. первые 2 секунды phase B. Прямое измерение
    «загрязнения» phase B остаточной активацией от phase A.
    """
    duration_s = n_steps * dt / 1000.0
    exc_total = int(history["exc_spikes"].sum().item())
    inh_total = int(history.get("total_inh_spikes", 0))

    ca = history["ca"]
    ca_max = float(ca.max().item())
    # Steady-state окно — 25–30 с (в третьей фазе pattern_A).
    steady_start = int(25000.0 / dt)
    steady_end = int(30000.0 / dt)
    a_astro_mean_steady = float(
        history["a_astro"][steady_start:steady_end].mean().item()
    )

    w_eff_hist = history["w_eff_mean"]
    w_eff_max = float(w_eff_hist.max().item())

    # Главная новая метрика — интерференция A → B на onset фазы B (10 с).
    phase_b_start = int(10000.0 / dt)
    phase_b_window_end = int(12000.0 / dt)
    interference_A_to_B = float(
        history["a_astro"][phase_b_start:phase_b_window_end].mean().item()
    )

    return {
        "e_rate_hz": exc_total / (n_exc * duration_s),
        "i_rate_hz": inh_total / (n_inh * duration_s),
        "ca_max": ca_max,
        "a_astro_mean_steady": a_astro_mean_steady,
        "w_eff_max": w_eff_max,
        "interference_A_to_B": interference_A_to_B,
        "tau_decay_ms_used": tau_decay_ms_used,
        "tau_rise_ms_used": tau_rise_ms_used,
        "n_steps": n_steps,
        "dt_ms": dt,
    }


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tau-decay-ms", type=float, default=None,
        help="Переопределение mGluR.tau_decay_ms (мс). По умолчанию — из baseline.yaml.",
    )
    parser.add_argument(
        "--output-suffix", type=str, default="",
        help='Суффикс для имени canonical_metrics<suffix>.json.',
    )
    parser.add_argument(
        "--metrics-only", action="store_true",
        help="Не строить PNG-графики (используется sweep'ом для экономии).",
    )
    return parser.parse_args()


def main():
    args = _parse_cli()

    config = load_config(BASELINE_CFG)
    if args.tau_decay_ms is not None:
        config["mgluR"]["tau_decay_ms"] = float(args.tau_decay_ms)
    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]
    n_inh = config["architecture"]["n_inhibitory"]
    tau_decay_ms_eff = float(config["mgluR"]["tau_decay_ms"])
    tau_rise_ms_eff = float(config["mgluR"]["tau_rise_ms"])

    duration_ms = 40000.0
    n_steps = int(duration_ms / dt)
    stim_steps = int(10000.0 / dt)

    print(f"[INFO] dt={dt} мс, n_steps={n_steps}, stim_steps={stim_steps}")
    print(f"[INFO] use_mgluR={config['mgluR']['use_mgluR']}, "
          f"τ_rise={tau_rise_ms_eff} мс, τ_decay={tau_decay_ms_eff} мс")

    torch.manual_seed(42)
    input_spikes = generate_switching_input(n_steps, n_input, dt, stim_steps)

    torch.manual_seed(42)
    net = ACMSNNNetwork(config)

    t0 = time.perf_counter()
    history = run_with_a_astro_history(net, input_spikes, stim_steps, dt)
    wall_time = time.perf_counter() - t0
    print(f"[INFO] Симуляция: {wall_time:.1f} с")

    # --- Метрики + JSON ---
    metrics = compute_canonical_metrics(
        history, net, n_exc, n_inh, n_steps, dt,
        tau_decay_ms_eff, tau_rise_ms_eff,
    )
    metrics["wall_time_s"] = round(wall_time, 2)
    suffix = f"_{args.output_suffix}" if args.output_suffix else ""
    json_path = OUT_DIR / f"canonical_metrics{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, allow_nan=True)
    print(f"[OK] Metrics saved: {json_path}")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # --- Графики (пропускаются при --metrics-only) ---
    if args.metrics_only:
        print("[INFO] --metrics-only: PNG-графики не строятся.")
        return

    # Усреднённые по доменам трассы для phase portraits.
    ca_mean_t = history["ca"].mean(dim=1)
    a_mean_t = history["a_astro"].mean(dim=1)

    print(f"[INFO] Phase onsets: {history['phase_onsets']}")
    print(f"[INFO] Сохраняю графики в {OUT_DIR}")

    domain_map = net.astrocytes.domain_map.cpu()
    plot_raster_by_domain(history, domain_map, OUT_DIR / "raster.png")

    plot_phase_portrait(
        ca_mean_t, a_mean_t, OUT_DIR / "phase_portrait_ca_aastro.png",
        x_label="средний Ca²⁺ по доменам",
        y_label="средний a_astro по доменам",
        title="Фазовый портрет (Ca²⁺, a_astro): mGluR-гистерезис",
    )

    plot_phase_portrait(
        ca_mean_t, history["w_eff_mean"], OUT_DIR / "phase_portrait_ca_weff.png",
        x_label="средний Ca²⁺ по доменам",
        y_label="средний w_eff по E→E синапсам",
        title="Фазовый портрет (Ca²⁺, w_eff)",
    )

    onset = history["phase_onsets"].get("pattern_A")
    if onset is not None:
        plot_psth_around_onset(
            history, onset_step=onset,
            window_pre_ms=2000.0, window_post_ms=8000.0, bin_size_ms=100.0,
            out_path=OUT_DIR / "psth_pattern_A_onset.png",
            label="pattern_A onset",
        )

    print(f"[OK] Графики сохранены в {OUT_DIR}")


if __name__ == "__main__":
    main()
