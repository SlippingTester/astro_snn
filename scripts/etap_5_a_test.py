"""A_test эксперимент: функциональная проверка mGluR через свип паузы.

Сценарий: warm-up(5s) → pattern_A(10s) → silence(D) → pattern_A_test(10s),
где D ∈ {3, 6, 10} сек.

Каждая длина паузы прогоняется в двух конфигурациях: mGluR (use_mgluR=True)
и Heaviside (use_mgluR=False). Все остальные параметры — из
configs/baseline.yaml. Три метрики на каждый прогон:

  1. time_to_90pct_weff_phase3_ms — время от onset фазы 3 до w_eff_mean ≥ 1.45.
  2. a_astro_at_onset_phase3 — остаточная активация астроцита в момент
     начала фазы 3 (прямое измерение «памяти»).
  3. e_rate_ratio — отношение средних E-rate в первые 2 с фазы 3 и фазы 1.

Сбор истории — напрямую через цикл step() (NetworkMonitor RingBuffer
слишком мал для полных 28–35 с прогонов).

Запуск:
    .venv/Scripts/python scripts/etap_5_a_test.py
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

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import torch

from experiments.acm_vs_snn import BASELINE_CFG, generate_switching_input
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


OUT_DIR = ROOT / "results" / "etap_5_a_test"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Параметры эксперимента ---
SILENCE_DURATIONS_S = [3, 6, 10]
CONFIGURATIONS = ["mgluR", "heaviside"]
SEED = 42
DT_MS = 0.1

WARMUP_S = 5.0
PATTERN_A_S = 10.0
PHASE_3_S = 10.0
W_EFF_THRESHOLD = 1.45   # 90% от теоретического плато 1.5
E_RATE_WINDOW_S = 2.0    # окно усреднения E-rate в начале фазы
TAU_DECAY_MS_DEFAULT = 2000.0  # из configs/baseline.yaml


def theoretical_a_residual(silence_s: float,
                           tau_decay_ms: float = TAU_DECAY_MS_DEFAULT) -> float:
    """exp(-Δt/τ_decay) — ожидаемое затухание mGluR за время silence."""
    return float(np.exp(-silence_s * 1000.0 / tau_decay_ms))


def build_input_stream(
    n_input: int,
    dt: float,
    warmup_steps: int,
    pattern_A_steps: int,
    silence_steps: int,
    phase_3_steps: int,
    seed_pattern: int,
    seed_pattern_test: int,
) -> torch.Tensor:
    """Сборка входного потока для всех 4 фаз.

    Использует ``generate_switching_input`` из ``experiments/acm_vs_snn.py``
    с трюком: при ``stim_steps_per_pattern == n_steps`` единственная активная
    фаза — phase=0 (чистый pattern_A), поэтому хелпер переиспользуется
    без модификаций. silence и warm-up — нули (без фона, чтобы изолировать
    эффект памяти астроцитов).
    """
    warmup = torch.zeros(warmup_steps, n_input)

    torch.manual_seed(seed_pattern)
    pattern_A = generate_switching_input(
        n_steps=pattern_A_steps,
        n_input=n_input,
        dt=dt,
        stim_steps_per_pattern=pattern_A_steps,
    )

    silence = torch.zeros(silence_steps, n_input)

    torch.manual_seed(seed_pattern_test)
    pattern_A_test = generate_switching_input(
        n_steps=phase_3_steps,
        n_input=n_input,
        dt=dt,
        stim_steps_per_pattern=phase_3_steps,
    )

    return torch.cat([warmup, pattern_A, silence, pattern_A_test], dim=0)


def run_single_experiment(
    silence_s: float,
    use_mgluR: bool,
    tau_decay_ms_override: float | None = None,
) -> dict:
    """Один прогон с заданной длиной паузы и типом кинетики.

    Если ``tau_decay_ms_override`` задано — переопределяет
    ``mgluR.tau_decay_ms`` в загруженном baseline-конфиге; всё остальное
    остаётся как в YAML. Используется sweep-скриптом Этапа 5.1.
    """
    config = load_config(BASELINE_CFG)
    config["mgluR"]["use_mgluR"] = use_mgluR
    if tau_decay_ms_override is not None:
        config["mgluR"]["tau_decay_ms"] = float(tau_decay_ms_override)
    config["monitoring"]["enabled"] = False
    tau_decay_ms_eff = float(config["mgluR"]["tau_decay_ms"])

    dt = config["simulation"]["dt"]
    n_input = config["architecture"]["n_input"]
    n_exc = config["architecture"]["n_excitatory"]

    n_steps_warmup = int(WARMUP_S * 1000 / dt)
    n_steps_pattern_A = int(PATTERN_A_S * 1000 / dt)
    n_steps_silence = int(silence_s * 1000 / dt)
    n_steps_phase_3 = int(PHASE_3_S * 1000 / dt)
    n_steps_total = (
        n_steps_warmup + n_steps_pattern_A + n_steps_silence + n_steps_phase_3
    )

    phase_starts = {
        "warmup": 0,
        "pattern_A": n_steps_warmup,
        "silence": n_steps_warmup + n_steps_pattern_A,
        "phase_3": n_steps_warmup + n_steps_pattern_A + n_steps_silence,
    }

    input_stream = build_input_stream(
        n_input=n_input,
        dt=dt,
        warmup_steps=n_steps_warmup,
        pattern_A_steps=n_steps_pattern_A,
        silence_steps=n_steps_silence,
        phase_3_steps=n_steps_phase_3,
        seed_pattern=SEED,
        seed_pattern_test=SEED + 100,
    )

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(config)
    net.reset()

    w_eff_history = np.zeros(n_steps_total, dtype=np.float32)
    a_astro_history = np.zeros(n_steps_total, dtype=np.float32)
    e_spikes_history = np.zeros(n_steps_total, dtype=np.int32)

    last_phase_idx = -1
    phase_boundaries = [
        (phase_starts["warmup"], "warmup"),
        (phase_starts["pattern_A"], "pattern_A"),
        (phase_starts["silence"], "silence"),
        (phase_starts["phase_3"], "pattern_A_test"),
    ]

    for t in range(n_steps_total):
        # Помечаем фазы (используем тот же шаблон, что в etap_5_mgluR_analysis.py)
        for idx, (start_step, name) in enumerate(phase_boundaries):
            if t == start_step and idx != last_phase_idx:
                net.set_phase(name)
                last_phase_idx = idx
                break

        state = net.step(input_stream[t], learn=True)

        w_eff_history[t] = float(net.syn_exc_exc.w_eff.mean().item())
        a_astro_history[t] = float(net.astrocytes.a_astro.mean().item())
        e_spikes_history[t] = int(state["exc_spikes"].sum().item())

        if t % 50000 == 0 and t > 0:
            print(f"    step {t}/{n_steps_total}")

    # --- Метрики ---
    phase_3_start = phase_starts["phase_3"]
    phase_1_start = phase_starts["pattern_A"]
    n_window = int(E_RATE_WINDOW_S * 1000 / dt)

    # 2. a_astro в onset фазы 3 (последний шаг silence до начала стимуляции)
    a_astro_at_onset = float(a_astro_history[phase_3_start - 1])

    # 1. Время до w_eff ≥ 1.45 в фазе 3
    w_eff_phase_3 = w_eff_history[phase_3_start : phase_3_start + n_steps_phase_3]
    above_threshold = np.where(w_eff_phase_3 >= W_EFF_THRESHOLD)[0]
    if len(above_threshold) > 0:
        time_to_90pct_ms = float(above_threshold[0] * dt)
        threshold_reached = True
    else:
        time_to_90pct_ms = None
        threshold_reached = False
    w_eff_max_in_phase3 = float(w_eff_phase_3.max())

    # 3. Отношение E-rate в первых 2 с фазы 3 vs фазы 1
    spikes_phase_3 = int(
        e_spikes_history[phase_3_start : phase_3_start + n_window].sum()
    )
    spikes_phase_1 = int(
        e_spikes_history[phase_1_start : phase_1_start + n_window].sum()
    )
    duration_s = n_window * dt / 1000.0
    e_rate_phase_3_first_2s = spikes_phase_3 / (duration_s * n_exc)
    e_rate_phase_1_first_2s = spikes_phase_1 / (duration_s * n_exc)
    if e_rate_phase_1_first_2s > 0:
        e_rate_ratio = e_rate_phase_3_first_2s / e_rate_phase_1_first_2s
    else:
        e_rate_ratio = None

    metrics = {
        "time_to_90pct_weff_phase3_ms": time_to_90pct_ms,
        "threshold_reached": threshold_reached,
        "w_eff_max_in_phase3": w_eff_max_in_phase3,
        "a_astro_at_onset_phase3": a_astro_at_onset,
        "a_astro_theoretical": (
            theoretical_a_residual(silence_s, tau_decay_ms_eff) if use_mgluR else 0.0
        ),
        "e_rate_phase_3_first_2s_hz": e_rate_phase_3_first_2s,
        "e_rate_phase_1_first_2s_hz": e_rate_phase_1_first_2s,
        "e_rate_ratio": e_rate_ratio,
        "tau_decay_ms_used": tau_decay_ms_eff,
    }

    histories = {
        "w_eff_history": w_eff_history,
        "a_astro_history": a_astro_history,
        "phase_starts": phase_starts,
        "n_steps_phase_3": n_steps_phase_3,
        "dt": dt,
    }

    return {"metrics": metrics, "histories": histories}


def plot_silence_vs_metric(results: dict, out_dir: Path) -> None:
    """Главная иллюстрация: time_to_90% vs длина паузы для mGluR и Heaviside."""
    fig, ax = plt.subplots(figsize=(8, 5))

    silences = SILENCE_DURATIONS_S
    colors = {"mgluR": "#534AB7", "heaviside": "#888780"}
    markers = {"mgluR": "o", "heaviside": "s"}

    for cfg_name in CONFIGURATIONS:
        ys = []
        not_reached_xs = []
        for s in silences:
            t90 = results[f"silence_{s}s"][cfg_name]["time_to_90pct_weff_phase3_ms"]
            if t90 is None:
                ys.append(np.nan)
                not_reached_xs.append(s)
            else:
                ys.append(t90)
        ax.plot(
            silences, ys, marker=markers[cfg_name], color=colors[cfg_name],
            linewidth=1.6, markersize=8, label=cfg_name,
        )
        for x in not_reached_xs:
            ax.scatter(
                [x], [ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1.0],
                marker="^", color=colors[cfg_name], s=120,
                edgecolors="black", linewidths=1.0,
            )
            ax.annotate(
                "not reached",
                xy=(x, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 1.0),
                xytext=(5, -10), textcoords="offset points",
                fontsize=8, color=colors[cfg_name],
            )

    ax.set_xlabel("Длина паузы (с)")
    ax.set_ylabel("time_to_90%·w_eff в фазе 3 (мс)")
    ax.set_title("Время восстановления отклика vs длина паузы")
    ax.set_xticks(silences)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "plot_silence_vs_metric.png", dpi=140)
    plt.close(fig)


def plot_psth_per_silence(histories: dict, out_dir: Path) -> None:
    """Три PSTH-плота, по одному на длину паузы.

    Каждый показывает фазу 3 (10 секунд) с двумя кривыми w_eff_mean(t)
    (mGluR vs Heaviside) + горизонтальная пунктирная линия на 1.45.
    """
    colors = {"mgluR": "#534AB7", "heaviside": "#888780"}

    for s in SILENCE_DURATIONS_S:
        fig, ax = plt.subplots(figsize=(10, 5))
        for cfg_name in CONFIGURATIONS:
            hist = histories[f"silence_{s}s"][cfg_name]
            start = hist["phase_starts"]["phase_3"]
            n_phase_3 = hist["n_steps_phase_3"]
            dt = hist["dt"]
            w_eff = hist["w_eff_history"][start : start + n_phase_3]
            t_axis = np.arange(n_phase_3) * dt / 1000.0  # секунды от onset
            ax.plot(
                t_axis, w_eff,
                color=colors[cfg_name], linewidth=1.4, label=cfg_name,
            )
        ax.axhline(
            W_EFF_THRESHOLD, color="#A32D2D", linestyle="--", linewidth=1.0,
            label=f"порог {W_EFF_THRESHOLD}",
        )
        ax.set_xlabel("Время от onset фазы 3 (с)")
        ax.set_ylabel("Средний w_eff (E→E)")
        ax.set_title(f"w_eff в фазе 3 после паузы {s} с")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / f"plot_psth_per_silence_{s}s.png", dpi=140)
        plt.close(fig)


def plot_a_astro_decay(results: dict, out_dir: Path) -> None:
    """Проверка теоретической модели: a_astro_at_onset vs длина паузы для mGluR."""
    silences = SILENCE_DURATIONS_S
    observed = [
        results[f"silence_{s}s"]["mgluR"]["a_astro_at_onset_phase3"]
        for s in silences
    ]
    theoretical = [theoretical_a_residual(s) for s in silences]

    fig, ax = plt.subplots(figsize=(8, 5))
    silence_fine = np.linspace(0, max(silences) + 1, 100)
    theory_curve = np.exp(-silence_fine * 1000.0 / TAU_DECAY_MS_DEFAULT)
    ax.plot(
        silence_fine, theory_curve,
        color="black", linestyle="--", linewidth=1.2,
        label=r"теория: $\exp(-\Delta t / \tau_{decay})$",
    )
    ax.scatter(
        silences, observed,
        color="#534AB7", s=80, zorder=5, label="mGluR (наблюдение)",
    )
    for s, obs, theo in zip(silences, observed, theoretical):
        ax.annotate(
            f"obs={obs:.4f}\ntheo={theo:.4f}",
            xy=(s, obs), xytext=(8, 8), textcoords="offset points",
            fontsize=8,
        )

    ax.set_xlabel("Длина паузы (с)")
    ax.set_ylabel("a_astro на onset фазы 3")
    ax.set_title("Проверка теоретической модели затухания mGluR")
    ax.set_xticks(silences)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "plot_a_astro_decay.png", dpi=140)
    plt.close(fig)


def _parse_cli() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tau-decay-ms", type=float, default=None,
        help="Переопределение mGluR.tau_decay_ms (мс). По умолчанию — из baseline.yaml.",
    )
    parser.add_argument(
        "--output-suffix", type=str, default="",
        help='Суффикс для имени JSON, например "tau2000_sanity". Пустой по умолчанию.',
    )
    parser.add_argument(
        "--metrics-only", action="store_true",
        help="Не строить PNG-графики (используется sweep'ом для экономии времени).",
    )
    parser.add_argument(
        "--silences", type=str, default=None,
        help='Список длин паузы через запятую, например "3,6,10". По умолчанию — '
             "все три (3, 6, 10 с).",
    )
    parser.add_argument(
        "--configurations", type=str, default=None,
        help='Список конфигураций через запятую: mgluR,heaviside. По умолчанию обе.',
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_cli()

    silences = (
        [float(s) for s in args.silences.split(",")]
        if args.silences else SILENCE_DURATIONS_S
    )
    configurations = (
        [c.strip() for c in args.configurations.split(",")]
        if args.configurations else CONFIGURATIONS
    )

    results: dict = {}
    histories: dict = {}

    overall_start = time.perf_counter()

    tau_decay_ms_used: float | None = None
    for silence_s in silences:
        key = f"silence_{int(silence_s) if float(silence_s).is_integer() else silence_s}s"
        results[key] = {}
        histories[key] = {}
        for cfg_name in configurations:
            use_mgluR = (cfg_name == "mgluR")
            print(f"\n=== silence={silence_s}s, config={cfg_name} ===")
            t0 = time.perf_counter()
            result = run_single_experiment(
                silence_s, use_mgluR,
                tau_decay_ms_override=args.tau_decay_ms,
            )
            elapsed = time.perf_counter() - t0
            print(f"  wall_time: {elapsed:.1f}s")
            for k, v in result["metrics"].items():
                print(f"  {k}: {v}")
            if tau_decay_ms_used is None:
                tau_decay_ms_used = result["metrics"]["tau_decay_ms_used"]
            results[key][cfg_name] = {
                **result["metrics"],
                "wall_time_s": round(elapsed, 2),
            }
            histories[key][cfg_name] = result["histories"]

    total_elapsed = time.perf_counter() - overall_start

    # --- Сохранение JSON (без больших numpy-массивов) ---
    suffix = f"_{args.output_suffix}" if args.output_suffix else ""
    json_path = OUT_DIR / f"a_test_results{suffix}.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "dt_ms": DT_MS,
                "tau_decay_ms": tau_decay_ms_used,
                "w_eff_threshold": W_EFF_THRESHOLD,
                "e_rate_window_s": E_RATE_WINDOW_S,
                "total_wall_time_s": round(total_elapsed, 2),
                "results": results,
            },
            f, indent=2, ensure_ascii=False, allow_nan=True,
        )
    print(f"\n[OK] Results saved: {json_path}")

    # --- Графики (пропускаются при --metrics-only) ---
    if args.metrics_only:
        print("[INFO] --metrics-only: PNG-графики не строятся.")
    else:
        # Plot-функции рассчитаны на полный набор (silence × {mgluR, heaviside}).
        # Если задан --silences или --configurations и набор не полный, плоты
        # могут упасть — это OK, suffix-режим обычно идёт с --metrics-only.
        try:
            plot_silence_vs_metric(results, OUT_DIR)
            plot_psth_per_silence(histories, OUT_DIR)
            plot_a_astro_decay(results, OUT_DIR)
            print(f"[OK] Plots saved to {OUT_DIR}")
        except (KeyError, IndexError) as exc:
            print(f"[WARN] Plot generation skipped due to {type(exc).__name__}: {exc}")
    print(f"\nTotal wall time: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
