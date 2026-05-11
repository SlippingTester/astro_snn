"""Sweep по k_half для обеих функциональных форм (Этап 6, шаг B4).

Прогоняет canonical 40 с для:
  - linear_static (референс, k_half не используется);
  - linear_denom × k_half ∈ {0.01, 0.05, 0.1, 0.5, 1.0};
  - hill_n2      × k_half ∈ {0.01, 0.05, 0.1, 0.5, 1.0}.

Итого 11 прогонов, бюджет ~3 ч CPU.

Метрики и логика прогона — те же, что в `scripts/etap_6_dyn_gap_analysis.py`,
но без сохранения HDF5 (только агрегаты в JSON, иначе ~1 ГБ).

Запуск:
    .venv/Scripts/python scripts/etap_6_k_half_sweep.py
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

K_HALF_VALUES = [0.01, 0.05, 0.1, 0.5, 1.0]
GAP_FORMS = ["linear_denom", "hill_n2"]


def _build_config(variant: str, k_half: float | None) -> dict:
    cfg = load_config(BASELINE_CFG)
    cfg["monitoring"]["enabled"] = False
    if variant == "linear_static":
        cfg["astrocytes"]["gap_junction"]["dynamic_gap"] = False
        cfg["astrocytes"]["gap_junction"]["gap_form"] = "linear_denom"
    else:
        cfg["astrocytes"]["gap_junction"]["dynamic_gap"] = True
        cfg["astrocytes"]["gap_junction"]["gap_form"] = variant
        cfg["astrocytes"]["gap_junction"]["k_half"] = k_half
    return cfg


def _compute_g_eff(astro, gap_form: str) -> torch.Tensor:
    if gap_form == "linear_denom":
        return astro.g_max / (1.0 + (astro.ca ** 2) / astro.k_half)
    elif gap_form == "hill_n2":
        return astro.g_max / (1.0 + (astro.ca ** 2) / (astro.k_half ** 2))
    else:
        return torch.full_like(astro.ca, astro.g_gap)


def run_point(gap_form: str, k_half: float | None, tag: str) -> dict:
    """Один прогон для (gap_form, k_half) или референса."""
    t0 = time.perf_counter()
    cfg = _build_config(gap_form, k_half)
    dt = cfg["simulation"]["dt"]
    n_input = cfg["architecture"]["n_input"]
    n_exc = cfg["architecture"]["n_excitatory"]
    n_inh = cfg["architecture"]["n_inhibitory"]
    alpha_val = cfg["astrocytes"]["alpha"]
    g_gap_static = cfg["astrocytes"]["gap_junction"]["g_gap"]
    is_dynamic = cfg["astrocytes"]["gap_junction"]["dynamic_gap"]
    eff_form = cfg["astrocytes"]["gap_junction"]["gap_form"]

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

    # Не храним всю историю — только агрегаты в steady-окне (5 секунд × 16 = 8 МБ)
    n_steady = steady_end - steady_start
    ca_steady = np.zeros((n_steady, n_astro), dtype=np.float32)
    a_steady = np.zeros((n_steady, n_astro), dtype=np.float32)
    g_eff_steady = np.zeros((n_steady, n_astro), dtype=np.float32)
    j_gap_steady = np.zeros((n_steady, n_astro), dtype=np.float32)

    w_eff_max_running = -1e9
    w_eff_min_running = 1e9
    ca_max_running = -1e9
    total_exc_spikes = 0
    total_inh_spikes = 0

    for t in range(n_steps):
        state = net.step(input_spikes[t], learn=True)

        total_exc_spikes += int(state["exc_spikes"].sum().item())
        total_inh_spikes += int(state["inh_spikes"].sum().item())

        w_eff_mean = float(net.syn_exc_exc.w_eff.mean().item())
        if w_eff_mean > w_eff_max_running:
            w_eff_max_running = w_eff_mean
        if w_eff_mean < w_eff_min_running:
            w_eff_min_running = w_eff_mean

        ca_max_t = float(net.astrocytes.ca.max().item())
        if ca_max_t > ca_max_running:
            ca_max_running = ca_max_t

        if steady_start <= t < steady_end:
            idx = t - steady_start
            ca_steady[idx] = net.astrocytes.ca.detach().cpu().numpy()
            a_steady[idx] = net.astrocytes.a_astro.detach().cpu().numpy()
            if is_dynamic:
                g_eff_t = _compute_g_eff(net.astrocytes, eff_form)
            else:
                g_eff_t = torch.full((n_astro,), g_gap_static)
            g_eff_steady[idx] = g_eff_t.detach().cpu().numpy()
            j_gap_t = net.astrocytes._gap_junction_current()
            j_gap_steady[idx] = j_gap_t.detach().cpu().numpy()

        if t % 100000 == 0 and t > 0:
            print(f"      step {t}/{n_steps}")

    wall_time = time.perf_counter() - t0

    ca_mean_steady = float(ca_steady.mean())
    ca_std_between_domains_steady = float(ca_steady.std(axis=1, ddof=0).mean())
    g_eff_mean_steady = float(g_eff_steady.mean())
    j_gap_mean_abs_steady = float(np.abs(j_gap_steady).mean())
    a_astro_mean_steady = float(a_steady.mean())

    if j_gap_mean_abs_steady > 1e-12:
        alpha_a_to_jgap_ratio = (alpha_val * a_astro_mean_steady) / j_gap_mean_abs_steady
    else:
        alpha_a_to_jgap_ratio = None

    return {
        "tag": tag,
        "gap_form": eff_form,
        "k_half": k_half,
        "dynamic_gap": is_dynamic,
        "e_rate_hz": total_exc_spikes / (n_exc * duration_s),
        "i_rate_hz": total_inh_spikes / (n_inh * duration_s),
        "ca_max": ca_max_running,
        "ca_mean_steady": ca_mean_steady,
        "ca_std_between_domains_steady": ca_std_between_domains_steady,
        "g_eff_mean_steady": g_eff_mean_steady,
        "j_gap_mean_abs_steady": j_gap_mean_abs_steady,
        "alpha_a_to_jgap_ratio": alpha_a_to_jgap_ratio,
        "a_astro_mean_steady": a_astro_mean_steady,
        "w_eff_max": w_eff_max_running,
        "w_eff_amplitude": w_eff_max_running - w_eff_min_running,
        "wall_time_s": round(wall_time, 2),
    }


def main() -> None:
    overall_t0 = time.perf_counter()
    results: dict = {
        "linear_static_ref": None,
        "linear_denom": [],
        "hill_n2": [],
    }

    print("\n=== linear_static (reference) ===")
    results["linear_static_ref"] = run_point("linear_static", None,
                                             tag="linear_static_ref")

    for gap_form in GAP_FORMS:
        for k_half in K_HALF_VALUES:
            tag = f"{gap_form}_k{k_half}"
            print(f"\n=== {tag} ===")
            results[gap_form].append(run_point(gap_form, k_half, tag=tag))

    overall_elapsed = time.perf_counter() - overall_t0

    out_json = OUT_DIR / "k_half_sweep.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": SEED,
                "duration_ms": int(DURATION_MS),
                "steady_window_s": [STEADY_START_S, STEADY_END_S],
                "k_half_values": K_HALF_VALUES,
                "gap_forms": GAP_FORMS,
                "total_wall_time_s": round(overall_elapsed, 2),
                "results": results,
            },
            f, indent=2, ensure_ascii=False, allow_nan=True,
        )
    print(f"\n[OK] Saved: {out_json}")
    print(f"Total wall time: {overall_elapsed:.1f}s = {overall_elapsed/60:.1f} min")

    _plot_sweep(results, OUT_DIR)


def _plot_sweep(results: dict, out_dir: Path) -> None:
    """4-панельный график sweep по k_half."""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    colors = {"linear_denom": "#534AB7", "hill_n2": "#0F6E56"}
    static_ref = results["linear_static_ref"]

    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    metrics_to_plot = [
        ("ca_std_between_domains_steady", "std($Ca^{2+}$) между астроцитами",
         "ca_std_between_domains_steady (steady, 25–30 с)"),
        ("alpha_a_to_jgap_ratio", r"$\alpha \cdot \langle a \rangle / \langle |J_{gap}| \rangle$",
         "alpha·a / J_gap"),
        ("e_rate_hz", "E-rate, Гц", "e_rate_hz"),
        ("g_eff_mean_steady", r"среднее $g_{\mathrm{eff}}$",
         "g_eff_mean_steady"),
    ]

    for ax, (key, ylabel, title) in zip(axes.flat, metrics_to_plot):
        for gap_form in GAP_FORMS:
            xs = []
            ys = []
            for point in results[gap_form]:
                xs.append(point["k_half"])
                ys.append(point[key])
            ax.plot(xs, ys, marker="o", color=colors[gap_form],
                    linewidth=1.5, markersize=7, label=gap_form)
        # Референсная горизонтальная линия от static
        ref_y = static_ref[key]
        if ref_y is not None:
            ax.axhline(ref_y, color="#888780", linestyle="--", linewidth=1.0,
                       alpha=0.7, label=f"linear_static = {ref_y:.4g}")
        ax.set_xscale("log")
        ax.set_xlabel(r"$k_{\mathrm{half}}$")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")
        ax.legend(loc="best", fontsize=8)

    fig.suptitle(r"Sweep по $k_{\mathrm{half}}$: линейная vs Hill$_2$ форма",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "k_half_sweep_plot.png", dpi=150)
    plt.close(fig)
    print(f"[OK] Plot saved: {out_dir / 'k_half_sweep_plot.png'}")


if __name__ == "__main__":
    main()
