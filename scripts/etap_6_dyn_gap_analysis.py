"""Сравнительный анализ dynamic gap junctions: 3 конфигурации × canonical 40 с.

Этап 6, шаг B2. Запускает canonical-сценарий (A→B→A→silence, seed=42) для
трёх конфигураций:

  1. linear_static  — `dynamic_gap=False` (референс);
  2. linear_dynamic — baseline.yaml как есть (`gap_form="linear_denom"`,
                      `dynamic_gap=True`); должен бит-в-бит совпадать с
                      baseline_metrics.json по e_rate_hz / ca_max;
  3. hill_dynamic   — `gap_form="hill_n2"`, `dynamic_gap=True`.

Собирает 8 агрегированных метрик и историю (Ca, g_eff, J_gap, a_astro,
w_eff_mean, spikes per domain) → JSON + HDF5.

Запуск:
    .venv/Scripts/python scripts/etap_6_dyn_gap_analysis.py
"""

from __future__ import annotations

import copy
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

import h5py
import numpy as np
import torch

from experiments.acm_vs_snn import BASELINE_CFG, generate_switching_input
from network.acm_snn import ACMSNNNetwork
from utils.config import load_config


OUT_DIR = ROOT / "results" / "etap_6_dyn_gap"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DURATION_MS = 40000.0
STIM_MS = 10000.0
STEADY_START_S = 25.0
STEADY_END_S = 30.0


def _build_config(variant: str) -> dict:
    """Собрать один из трёх вариантов конфигурации."""
    cfg = load_config(BASELINE_CFG)
    if variant == "linear_static":
        cfg["astrocytes"]["gap_junction"]["dynamic_gap"] = False
        cfg["astrocytes"]["gap_junction"]["gap_form"] = "linear_denom"
    elif variant == "linear_dynamic":
        cfg["astrocytes"]["gap_junction"]["dynamic_gap"] = True
        cfg["astrocytes"]["gap_junction"]["gap_form"] = "linear_denom"
    elif variant == "hill_dynamic":
        cfg["astrocytes"]["gap_junction"]["dynamic_gap"] = True
        cfg["astrocytes"]["gap_junction"]["gap_form"] = "hill_n2"
    else:
        raise ValueError(f"Unknown variant: {variant!r}")
    cfg["monitoring"]["enabled"] = False
    return cfg


def _compute_g_eff(astro, gap_form: str) -> torch.Tensor:
    """Внешний расчёт g_eff(Ca) — та же формула, что внутри
    _gap_junction_current. Используется только для записи в history.
    """
    if gap_form == "linear_denom":
        return astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    elif gap_form == "hill_n2":
        return astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    else:
        return torch.full_like(astro.ca, astro.g_gap)


def run_variant(variant: str) -> dict:
    """Один прогон canonical 40 с для заданного варианта.

    Возвращает dict с агрегированными метриками. Историю сохраняет в HDF5.
    """
    print(f"\n=== {variant} ===")
    t0 = time.perf_counter()

    cfg = _build_config(variant)
    dt = cfg["simulation"]["dt"]
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    alpha_val = cfg["astrocytes"]["alpha"]
    g_gap_static = cfg["astrocytes"]["gap_junction"]["g_gap"]
    is_dynamic = cfg["astrocytes"]["gap_junction"]["dynamic_gap"]
    gap_form = cfg["astrocytes"]["gap_junction"]["gap_form"]

    n_steps = int(DURATION_MS / dt)
    stim_steps = int(STIM_MS / dt)
    steady_start = int(STEADY_START_S * 1000 / dt)
    steady_end = int(STEADY_END_S * 1000 / dt)
    duration_s = n_steps * dt / 1000.0

    torch.manual_seed(SEED)
    input_spikes = generate_switching_input(n_steps, n_input, dt, stim_steps)

    torch.manual_seed(SEED)
    net = ACMSNNNetwork(copy.deepcopy(cfg))
    net.reset()

    n_astro = net.astrocytes.n_astrocytes

    # Истории
    ca_history = np.zeros((n_steps, n_astro), dtype=np.float32)
    a_astro_history = np.zeros((n_steps, n_astro), dtype=np.float32)
    g_eff_history = np.zeros((n_steps, n_astro), dtype=np.float32)
    j_gap_history = np.zeros((n_steps, n_astro), dtype=np.float32)
    w_eff_mean_history = np.zeros(n_steps, dtype=np.float32)
    spike_counts_history = np.zeros((n_steps, n_astro), dtype=np.int32)

    total_exc_spikes = 0
    total_inh_spikes = 0

    for t in range(n_steps):
        state = net.step(input_spikes[t], learn=True)

        ca_history[t] = net.astrocytes.ca.detach().cpu().numpy()
        a_astro_history[t] = net.astrocytes.a_astro.detach().cpu().numpy()

        # g_eff после обновления Ca (для аналитического snapshot)
        if is_dynamic:
            g_eff_t = _compute_g_eff(net.astrocytes, gap_form)
        else:
            g_eff_t = torch.full((n_astro,), g_gap_static)
        g_eff_history[t] = g_eff_t.detach().cpu().numpy()

        # J_gap при текущем Ca (используем тот же метод модели)
        j_gap_t = net.astrocytes._gap_junction_current()
        j_gap_history[t] = j_gap_t.detach().cpu().numpy()

        w_eff_mean_history[t] = float(net.syn_exc_exc.w_eff.mean().item())

        # Спайки по доменам через domain_map
        spikes_per_dom = torch.zeros(n_astro)
        spikes_per_dom.scatter_add_(0, net.astrocytes.domain_map,
                                    state["exc_spikes"].cpu())
        spike_counts_history[t] = spikes_per_dom.numpy().astype(np.int32)

        total_exc_spikes += int(state["exc_spikes"].sum().item())
        total_inh_spikes += int(state["inh_spikes"].sum().item())

        if t % 50000 == 0 and t > 0:
            print(f"  step {t}/{n_steps}")

    wall_time = time.perf_counter() - t0

    # --- Агрегированные метрики ---
    ca_steady = ca_history[steady_start:steady_end]   # (n_steady, n_astro)
    a_steady = a_astro_history[steady_start:steady_end]
    g_eff_steady = g_eff_history[steady_start:steady_end]
    j_gap_steady = j_gap_history[steady_start:steady_end]

    e_rate_hz = total_exc_spikes / (n_exc * duration_s)
    i_rate_hz = total_inh_spikes / (n_inh * duration_s)

    ca_max = float(ca_history.max())
    ca_mean_steady = float(ca_steady.mean())
    # Главная метрика «изоляции доменов»:
    # std между астроцитами в каждый момент времени, потом среднее по 25–30 с.
    ca_std_between_domains_steady = float(ca_steady.std(axis=1, ddof=0).mean())

    g_eff_mean_steady = float(g_eff_steady.mean())
    j_gap_mean_abs_steady = float(np.abs(j_gap_steady).mean())

    a_astro_mean_steady = float(a_steady.mean())
    if j_gap_mean_abs_steady > 1e-12:
        alpha_a_to_jgap_ratio = (alpha_val * a_astro_mean_steady) / j_gap_mean_abs_steady
    else:
        alpha_a_to_jgap_ratio = None

    w_eff_max = float(w_eff_mean_history.max())
    w_eff_min = float(w_eff_mean_history.min())
    w_eff_amplitude = w_eff_max - w_eff_min

    metrics = {
        "e_rate_hz": e_rate_hz,
        "i_rate_hz": i_rate_hz,
        "ca_max": ca_max,
        "ca_mean_steady": ca_mean_steady,
        "ca_std_between_domains_steady": ca_std_between_domains_steady,
        "g_eff_mean_steady": g_eff_mean_steady,
        "j_gap_mean_abs_steady": j_gap_mean_abs_steady,
        "alpha_a_to_jgap_ratio": alpha_a_to_jgap_ratio,
        "a_astro_mean_steady": a_astro_mean_steady,
        "w_eff_max": w_eff_max,
        "w_eff_amplitude": w_eff_amplitude,
        "wall_time_s": round(wall_time, 2),
        "variant": variant,
        "dynamic_gap": is_dynamic,
        "gap_form": gap_form,
    }

    # --- HDF5 ---
    h5_path = OUT_DIR / f"history_{variant}.h5"
    with h5py.File(h5_path, "w") as h5:
        h5.create_dataset("ca_history", data=ca_history, compression="gzip")
        h5.create_dataset("a_astro_history", data=a_astro_history, compression="gzip")
        h5.create_dataset("g_eff_history", data=g_eff_history, compression="gzip")
        h5.create_dataset("j_gap_history", data=j_gap_history, compression="gzip")
        h5.create_dataset("w_eff_mean_history", data=w_eff_mean_history, compression="gzip")
        h5.create_dataset("spike_counts_history", data=spike_counts_history, compression="gzip")
        h5.attrs["variant"] = variant
        h5.attrs["dynamic_gap"] = int(is_dynamic)
        h5.attrs["gap_form"] = gap_form
        h5.attrs["seed"] = SEED
        h5.attrs["dt_ms"] = dt
        h5.attrs["n_steps"] = n_steps
        h5.attrs["alpha"] = alpha_val
    print(f"  history saved: {h5_path}")

    for k, v in metrics.items():
        print(f"  {k}: {v}")

    return metrics


def main() -> None:
    variants = ["linear_static", "linear_dynamic", "hill_dynamic"]
    results: dict = {}

    overall_t0 = time.perf_counter()
    for variant in variants:
        results[variant] = run_variant(variant)
    overall_elapsed = time.perf_counter() - overall_t0

    out_json = OUT_DIR / "aggregated_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "duration_ms": int(DURATION_MS),
                "steady_window_s": [STEADY_START_S, STEADY_END_S],
                "total_wall_time_s": round(overall_elapsed, 2),
                "results": results,
            },
            f, indent=2, ensure_ascii=False, allow_nan=True,
        )
    print(f"\n[OK] Metrics saved: {out_json}")
    print(f"Total wall time: {overall_elapsed:.1f}s")


if __name__ == "__main__":
    main()
