"""A_test-replay с формой gap = hill_n2 (Этап 6, шаг B5).

Повторяет протокол A_test Этапа 5 (warm-up 5 с → pattern_A 10 с →
silence ∈ {3, 6, 10} с → pattern_A_test 10 с), но с `gap_form="hill_n2"`.
Только 3 прогона (mGluR + hill_n2), seed=42.

Сравнение с готовыми результатами Этапа 5
(results/etap_5_a_test/a_test_results.json) — линии mGluR+linear и
Heaviside+linear уже посчитаны. Здесь добавляется третья ось — линия
mGluR+hill.

Запуск:
    .venv/Scripts/python scripts/etap_6_a_test_hill.py
"""

from __future__ import annotations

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


OUT_DIR = ROOT / "results" / "etap_6_dyn_gap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ETAP_5_JSON = ROOT / "results" / "etap_5_a_test" / "a_test_results.json"

SILENCE_DURATIONS_S = [3, 6, 10]
SEED = 42
DT_MS = 0.1
WARMUP_S = 5.0
PATTERN_A_S = 10.0
PHASE_3_S = 10.0
W_EFF_THRESHOLD = 1.45
E_RATE_WINDOW_S = 2.0
TAU_DECAY_MS = 2000.0


def theoretical_a_residual(silence_s: float) -> float:
    return float(np.exp(-silence_s * 1000.0 / TAU_DECAY_MS))


def _build_config(use_mgluR: bool, gap_form: str) -> dict:
    cfg = load_config(BASELINE_CFG)
    cfg["mgluR"]["use_mgluR"] = use_mgluR
    cfg["astrocytes"]["gap_junction"]["gap_form"] = gap_form
    cfg["astrocytes"]["gap_junction"]["dynamic_gap"] = True
    cfg["monitoring"]["enabled"] = False
    return cfg


def build_input_stream(n_input, dt, warmup_steps, pattern_A_steps,
                       silence_steps, phase_3_steps,
                       seed_pattern, seed_pattern_test):
    """Те же фазы, что в etap_5_a_test.py."""
    warmup = torch.zeros(warmup_steps, n_input)
    torch.manual_seed(seed_pattern)
    pattern_A = generate_switching_input(
        n_steps=pattern_A_steps, n_input=n_input, dt=dt,
        stim_steps_per_pattern=pattern_A_steps,
    )
    silence = torch.zeros(silence_steps, n_input)
    torch.manual_seed(seed_pattern_test)
    pattern_A_test = generate_switching_input(
        n_steps=phase_3_steps, n_input=n_input, dt=dt,
        stim_steps_per_pattern=phase_3_steps,
    )
    return torch.cat([warmup, pattern_A, silence, pattern_A_test], dim=0)


def run_single_experiment(silence_s: float, gap_form: str) -> dict:
    """Один прогон mGluR + указанная форма gap."""
    cfg = _build_config(use_mgluR=True, gap_form=gap_form)
    dt = cfg["simulation"]["dt"]
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]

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
        n_input=n_input, dt=dt,
        warmup_steps=n_steps_warmup, pattern_A_steps=n_steps_pattern_A,
        silence_steps=n_steps_silence, phase_3_steps=n_steps_phase_3,
        seed_pattern=SEED, seed_pattern_test=SEED + 100,
    )

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(cfg)
    net.reset()

    w_eff_history = np.zeros(n_steps_total, dtype=np.float32)
    a_astro_history = np.zeros(n_steps_total, dtype=np.float32)
    e_spikes_history = np.zeros(n_steps_total, dtype=np.int32)

    boundaries = [
        (phase_starts["warmup"], "warmup"),
        (phase_starts["pattern_A"], "pattern_A"),
        (phase_starts["silence"], "silence"),
        (phase_starts["phase_3"], "pattern_A_test"),
    ]
    last_idx = -1

    for t in range(n_steps_total):
        for idx, (start_step, name) in enumerate(boundaries):
            if t == start_step and idx != last_idx:
                net.set_phase(name)
                last_idx = idx
                break

        state = net.step(input_stream[t], learn=True)

        w_eff_history[t] = float(net.syn_exc_exc.w_eff.mean().item())
        a_astro_history[t] = float(net.astrocytes.a_astro.mean().item())
        e_spikes_history[t] = int(state["exc_spikes"].sum().item())

        if t % 50000 == 0 and t > 0:
            print(f"    step {t}/{n_steps_total}")

    phase_3_start = phase_starts["phase_3"]
    phase_1_start = phase_starts["pattern_A"]
    n_window = int(E_RATE_WINDOW_S * 1000 / dt)

    a_astro_at_onset = float(a_astro_history[phase_3_start - 1])

    w_eff_phase_3 = w_eff_history[phase_3_start : phase_3_start + n_steps_phase_3]
    above_threshold = np.where(w_eff_phase_3 >= W_EFF_THRESHOLD)[0]
    if len(above_threshold) > 0:
        time_to_90pct_ms = float(above_threshold[0] * dt)
        threshold_reached = True
    else:
        time_to_90pct_ms = None
        threshold_reached = False
    w_eff_max_in_phase3 = float(w_eff_phase_3.max())

    spikes_phase_3 = int(e_spikes_history[phase_3_start : phase_3_start + n_window].sum())
    spikes_phase_1 = int(e_spikes_history[phase_1_start : phase_1_start + n_window].sum())
    duration_s = n_window * dt / 1000.0
    e_rate_phase_3 = spikes_phase_3 / (duration_s * n_exc)
    e_rate_phase_1 = spikes_phase_1 / (duration_s * n_exc)
    e_rate_ratio = (
        e_rate_phase_3 / e_rate_phase_1 if e_rate_phase_1 > 0 else None
    )

    return {
        "silence_s": silence_s,
        "gap_form": gap_form,
        "use_mgluR": True,
        "time_to_90pct_weff_phase3_ms": time_to_90pct_ms,
        "threshold_reached": threshold_reached,
        "w_eff_max_in_phase3": w_eff_max_in_phase3,
        "a_astro_at_onset_phase3": a_astro_at_onset,
        "a_astro_theoretical": theoretical_a_residual(silence_s),
        "e_rate_phase_3_first_2s_hz": e_rate_phase_3,
        "e_rate_phase_1_first_2s_hz": e_rate_phase_1,
        "e_rate_ratio": e_rate_ratio,
    }


def main() -> None:
    overall_t0 = time.perf_counter()
    results = {}

    for silence_s in SILENCE_DURATIONS_S:
        print(f"\n=== silence={silence_s}s, mGluR+hill_n2 ===")
        t0 = time.perf_counter()
        res = run_single_experiment(silence_s, gap_form="hill_n2")
        elapsed = time.perf_counter() - t0
        res["wall_time_s"] = round(elapsed, 2)
        print(f"  wall_time: {elapsed:.1f}s")
        for k, v in res.items():
            print(f"  {k}: {v}")
        results[f"silence_{silence_s}s"] = res

    overall_elapsed = time.perf_counter() - overall_t0

    # --- Сохранение JSON ---
    out_json = OUT_DIR / "a_test_hill_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "tau_decay_ms": TAU_DECAY_MS,
                "w_eff_threshold": W_EFF_THRESHOLD,
                "e_rate_window_s": E_RATE_WINDOW_S,
                "total_wall_time_s": round(overall_elapsed, 2),
                "results": results,
            },
            f, indent=2, ensure_ascii=False, allow_nan=True,
        )
    print(f"\n[OK] Saved: {out_json}")
    print(f"Total wall time: {overall_elapsed:.1f}s")

    _make_comparison_plot(results, OUT_DIR)


def _make_comparison_plot(hill_results: dict, out_dir: Path) -> None:
    """Совместный график: mGluR+linear, mGluR+hill, Heaviside+linear."""
    if not ETAP_5_JSON.exists():
        print(f"[WARN] {ETAP_5_JSON} not found — пропускаю combined plot")
        return
    etap_5 = json.loads(ETAP_5_JSON.read_text(encoding="utf-8"))

    xs = SILENCE_DURATIONS_S
    y_mgluR_linear = [etap_5["results"][f"silence_{s}s"]["mgluR"]["e_rate_ratio"] for s in xs]
    y_mgluR_hill = [hill_results[f"silence_{s}s"]["e_rate_ratio"] for s in xs]
    y_heaviside = [etap_5["results"][f"silence_{s}s"]["heaviside"]["e_rate_ratio"] for s in xs]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(xs, y_mgluR_linear, marker="o", linewidth=1.8, markersize=9,
            color="#534AB7", label="mGluR + linear_denom (Этап 5)")
    ax.plot(xs, y_mgluR_hill, marker="D", linewidth=1.8, markersize=9,
            color="#0F6E56", label="mGluR + hill_n2 (Этап 6, B5)")
    ax.plot(xs, y_heaviside, marker="s", linewidth=1.5, markersize=8,
            color="#888780", linestyle=":", label="Heaviside + linear_denom (Этап 5)")
    ax.axhline(1.0, color="black", linestyle="--", linewidth=0.7, alpha=0.4)

    ax.set_xlabel("Длина паузы (с)")
    ax.set_ylabel(r"$e_{\mathrm{rate}}$(phase 3, first 2s) / $e_{\mathrm{rate}}$(phase 1, first 2s)")
    ax.set_title(
        "Устойчивость mGluR-эффекта к форме gap junction gating\n"
        "(A_test: warm-up 5с → pattern_A 10с → silence D с → pattern_A_test 10с)"
    )
    ax.set_xticks(xs)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    out_path = out_dir / "a_test_form_comparison_plot.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Combined plot saved: {out_path}")


if __name__ == "__main__":
    main()
