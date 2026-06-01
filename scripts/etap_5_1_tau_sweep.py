"""Параметрический sweep по τ_decay для mGluR-кинетики (Этап 5.1).

Запускает 5 точек × 4 прогона (1 canonical 40 с + 3 A_test с silence ∈
{3, 6, 10} с) = 20 прогонов canonical+A_test. Для контрольной точки
τ_decay = 2000 мс ассертит бит-в-бит воспроизведение результатов Этапа 5.

Использует CLI-параметризацию (`--tau-decay-ms`), введённую в B1, через
прямой импорт функций из `etap_5_a_test.py` и `etap_5_mgluR_analysis.py` —
быстрее, чем subprocess (нет повторной загрузки PyTorch), и удобнее для
сбора метрик.

Запуск:
    .venv/Scripts/python scripts/etap_5_1_tau_sweep.py
Время: ~3.5 ч CPU.
"""

from __future__ import annotations

import copy
import json
import math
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

import torch

from experiments.acm_vs_snn import BASELINE_CFG, generate_switching_input
from network.acm_snn import ACMSNNNetwork
from scripts.etap_5_a_test import run_single_experiment
from scripts.etap_5_mgluR_analysis import (
    compute_canonical_metrics, run_with_a_astro_history,
)
from utils.config import load_config


OUT_DIR = ROOT / "results" / "etap_5_mgluR"
SWEEP_DIR = OUT_DIR / "sweep_outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SWEEP_DIR.mkdir(parents=True, exist_ok=True)

# --- Параметры свипа ---
TAU_VALUES_MS = [500, 1000, 2000, 4000, 8000]
SILENCE_DURATIONS_S = [3, 6, 10]
SEED = 42
CONTROL_TAU_MS = 2000.0
# Эталоны Этапа 5 для τ=2000 (из results/etap_5_a_test/a_test_results.json).
# Используются для бит-в-бит sanity-сверки.
ETAP_5_REFERENCE = {
    "silence_3s": {
        "e_rate_ratio": 1.2570652173913044,
        "a_astro_at_onset_phase3": 0.4981231093406677,
        "time_to_90pct_weff_phase3_ms": 8505.0,
    },
    "silence_6s": {
        "e_rate_ratio": 1.0639130434782609,
        "a_astro_at_onset_phase3": 0.11317108571529388,
        "time_to_90pct_weff_phase3_ms": None,
    },
    "silence_10s": {
        "e_rate_ratio": 1.0196739130434782,
        "a_astro_at_onset_phase3": 0.01531032845377922,
        "time_to_90pct_weff_phase3_ms": None,
    },
}


def run_canonical_for_tau(tau_decay_ms: float) -> dict:
    """Один canonical 40 сек с указанным τ_decay. Возвращает метрики."""
    cfg = load_config(BASELINE_CFG)
    cfg["mgluR"]["tau_decay_ms"] = float(tau_decay_ms)
    cfg["monitoring"]["enabled"] = False

    dt = cfg["simulation"]["dt"]
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    tau_rise_ms_eff = float(cfg["mgluR"]["tau_rise_ms"])
    tau_decay_ms_eff = float(cfg["mgluR"]["tau_decay_ms"])

    duration_ms = 40000.0
    n_steps = int(duration_ms / dt)
    stim_steps = int(10000.0 / dt)

    torch.manual_seed(SEED)
    input_spikes = generate_switching_input(n_steps, n_input, dt, stim_steps)

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(copy.deepcopy(cfg))

    t0 = time.perf_counter()
    history = run_with_a_astro_history(net, input_spikes, stim_steps, dt)
    wall_time = time.perf_counter() - t0

    metrics = compute_canonical_metrics(
        history, net, n_exc, n_inh, n_steps, dt,
        tau_decay_ms_eff, tau_rise_ms_eff,
    )
    metrics["wall_time_s"] = round(wall_time, 2)
    return metrics


def derive_tau_metrics(a_test_per_silence: dict, tau_target_ms: float) -> dict:
    """Восстановленная τ_decay из отношений соседних точек.

    obs(silence_b)/obs(silence_a) ≈ exp(-(b-a)*1000 / τ_decay_emp)
    """
    obs3 = a_test_per_silence["silence_3s"]["a_astro_at_onset_phase3"]
    obs6 = a_test_per_silence["silence_6s"]["a_astro_at_onset_phase3"]
    obs10 = a_test_per_silence["silence_10s"]["a_astro_at_onset_phase3"]

    if obs6 > 0 and obs3 > 0:
        tau_emp_36 = -3000.0 / math.log(obs6 / obs3)
    else:
        tau_emp_36 = None
    if obs10 > 0 and obs6 > 0:
        tau_emp_610 = -4000.0 / math.log(obs10 / obs6)
    else:
        tau_emp_610 = None

    if tau_emp_36 is not None and tau_emp_610 is not None:
        tau_emp_mean = 0.5 * (tau_emp_36 + tau_emp_610)
        rel_error_pct = 100.0 * (tau_emp_mean - tau_target_ms) / tau_target_ms
    else:
        tau_emp_mean = None
        rel_error_pct = None

    return {
        "tau_decay_emp_36_ms": tau_emp_36,
        "tau_decay_emp_610_ms": tau_emp_610,
        "tau_decay_emp_mean_ms": tau_emp_mean,
        "relative_error_pct": rel_error_pct,
    }


def _sanity_check_control_point(point: dict) -> None:
    """Сверка τ=2000 с Этапом 5 (бит-в-бит)."""
    print("\n=== Sanity: τ=2000 vs Этап 5 ===")
    for s_key, ref in ETAP_5_REFERENCE.items():
        actual = point["a_test"][s_key]
        for metric_name, ref_value in ref.items():
            got = actual[metric_name]
            if ref_value is None and got is None:
                ok = True
            elif ref_value is None or got is None:
                ok = False
            else:
                ok = abs(got - ref_value) < 1e-6
            status = "OK" if ok else "FAIL"
            print(f"  [{status}] {s_key}.{metric_name}: got={got}, ref={ref_value}")
            if not ok:
                raise AssertionError(
                    f"Sanity-check провалился: {s_key}.{metric_name} = {got}, "
                    f"ожидалось {ref_value}"
                )
    print("  Контрольная точка τ=2000 воспроизводит Этап 5 побитово.")


def main() -> None:
    overall_t0 = time.perf_counter()
    results: list[dict] = []

    for tau in TAU_VALUES_MS:
        print(f"\n\n========== τ_decay = {tau} мс ==========")

        # --- Canonical ---
        print(f"\n--- Canonical 40 с (τ={tau}) ---")
        canonical = run_canonical_for_tau(float(tau))
        snapshot_path = SWEEP_DIR / f"canonical_tau{tau}.json"
        with open(snapshot_path, "w", encoding="utf-8") as f:
            json.dump(canonical, f, indent=2, ensure_ascii=False, allow_nan=True)
        print(f"  saved: {snapshot_path.name}")
        for k, v in canonical.items():
            print(f"    {k}: {v}")

        # --- A_test ×3 ---
        a_test_per_silence: dict = {}
        for silence_s in SILENCE_DURATIONS_S:
            print(f"\n--- A_test silence={silence_s}s (τ={tau}) ---")
            t0 = time.perf_counter()
            result = run_single_experiment(
                float(silence_s), use_mgluR=True,
                tau_decay_ms_override=float(tau),
            )
            elapsed = time.perf_counter() - t0
            metrics = {**result["metrics"], "wall_time_s": round(elapsed, 2)}
            key = f"silence_{silence_s}s"
            a_test_per_silence[key] = metrics
            snap = SWEEP_DIR / f"a_test_tau{tau}_silence{silence_s}.json"
            with open(snap, "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False, allow_nan=True)
            print(f"  saved: {snap.name}  wall_time={elapsed:.1f}s")
            for k, v in metrics.items():
                print(f"    {k}: {v}")

        derived = derive_tau_metrics(a_test_per_silence, float(tau))
        print(f"\n  derived: {derived}")

        point = {
            "tau_decay_ms": tau,
            "canonical": canonical,
            "a_test": a_test_per_silence,
            "derived": derived,
        }
        results.append(point)

    overall_elapsed = time.perf_counter() - overall_t0

    # --- Sanity: τ=2000 совпадает с Этапом 5 ---
    control = next(r for r in results if r["tau_decay_ms"] == 2000)
    _sanity_check_control_point(control)

    # --- Combined JSON ---
    combined = {
        "metadata": {
            "task": "etap_5.1_tau_sweep",
            "seed": SEED,
            "tau_rise_ms": 500,
            "tau_values_ms": TAU_VALUES_MS,
            "silence_durations_s": SILENCE_DURATIONS_S,
            "gap_form": "linear_denom",
            "n_runs_total": len(TAU_VALUES_MS) * (1 + len(SILENCE_DURATIONS_S)),
            "total_wall_time_s": round(overall_elapsed, 2),
        },
        "results": results,
    }
    combined_path = OUT_DIR / "tau_sweep.json"
    with open(combined_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2, ensure_ascii=False, allow_nan=True)
    print(f"\n[OK] Combined results: {combined_path}")
    print(f"Total wall time: {overall_elapsed:.1f}s = {overall_elapsed/60:.1f} min")


if __name__ == "__main__":
    main()
