"""Графический анализ dynamic gap junctions (Этап 6, шаг B3).

Использует HDF5-истории и JSON-агрегаты от scripts/etap_6_dyn_gap_analysis.py.
Создаёт 5 PNG в results/etap_6_dyn_gap/:

  1. response_curves_comparison.png — g_eff(Ca) для обеих форм (аналитика).
  2. phase_portrait_ca_geff.png — фазовый портрет (Ca, g_eff) для dynamic-веток.
  3. ca_std_timeseries.png — std(Ca) по астроцитам во времени, 3 кривые.
  4. alpha_vs_jgap_bar.png — α·⟨a⟩ vs ⟨|J_gap|⟩ в steady-state.
  5. ca_per_domain_timeseries.png — 3 субграфика, по 16 кривых каждый.

Запуск:
    .venv/Scripts/python scripts/etap_6_dyn_gap_plots.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

import h5py
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = ROOT / "results" / "etap_6_dyn_gap"
DT_MS = 0.1
DURATION_MS = 40000.0
N_STEPS = int(DURATION_MS / DT_MS)
PHASE_LINES_S = [10.0, 20.0, 30.0]   # границы фаз A→B→A→silence

COLORS = {
    "linear_static": "#888780",
    "linear_dynamic": "#534AB7",
    "hill_dynamic": "#0F6E56",
}

LABELS = {
    "linear_static": "linear_static (dynamic_gap=False)",
    "linear_dynamic": "linear_denom (current NIR)",
    "hill_dynamic": "hill_n2",
}


def _load_history(variant: str) -> dict:
    """Прочитать HDF5-историю для одного варианта."""
    h5_path = OUT_DIR / f"history_{variant}.h5"
    with h5py.File(h5_path, "r") as h5:
        return {
            "ca": h5["ca_history"][:],
            "a_astro": h5["a_astro_history"][:],
            "g_eff": h5["g_eff_history"][:],
            "j_gap": h5["j_gap_history"][:],
            "w_eff": h5["w_eff_mean_history"][:],
            "variant": variant,
            "dynamic_gap": bool(h5.attrs["dynamic_gap"]),
            "gap_form": h5.attrs["gap_form"],
        }


def plot_response_curves(out_dir: Path) -> None:
    """Plot 1: аналитические g_eff(Ca) для обеих форм."""
    g_max = 0.05
    k_half = 0.1
    ca = np.linspace(0.0, 1.5, 400)
    g_linear = g_max / (1.0 + ca ** 2 / k_half)
    g_hill = g_max / (1.0 + ca ** 2 / k_half ** 2)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(ca, g_linear / g_max, color=COLORS["linear_dynamic"],
            linewidth=2.0, label=r"linear_denom: $g_{\max}/(1+Ca^2/k_{\mathrm{half}})$")
    ax.plot(ca, g_hill / g_max, color=COLORS["hill_dynamic"],
            linewidth=2.0, label=r"hill_n2: $g_{\max}/(1+Ca^2/k_{\mathrm{half}}^2)$")

    half_linear = np.sqrt(k_half)
    half_hill = k_half
    ax.axvline(half_linear, color=COLORS["linear_dynamic"],
               linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axvline(half_hill, color=COLORS["hill_dynamic"],
               linestyle="--", linewidth=0.9, alpha=0.7)
    ax.axhline(0.5, color="#A32D2D", linestyle=":", linewidth=0.7, alpha=0.6)

    ax.annotate(
        rf"$Ca=\sqrt{{k_{{half}}}}={half_linear:.3f}$",
        xy=(half_linear, 0.5), xytext=(half_linear + 0.05, 0.55),
        fontsize=10, color=COLORS["linear_dynamic"],
        arrowprops=dict(arrowstyle="->", color=COLORS["linear_dynamic"], lw=0.7),
    )
    ax.annotate(
        rf"$Ca=k_{{half}}={half_hill:.3f}$",
        xy=(half_hill, 0.5), xytext=(half_hill + 0.15, 0.68),
        fontsize=10, color=COLORS["hill_dynamic"],
        arrowprops=dict(arrowstyle="->", color=COLORS["hill_dynamic"], lw=0.7),
    )

    ax.set_xlabel(r"$Ca^{2+}$")
    ax.set_ylabel(r"$g_{\mathrm{eff}}/g_{\max}$")
    ax.set_title("Сравнение функциональных форм gap junction gating "
                 r"($k_{\mathrm{half}}=0.1$)")
    ax.set_xlim(0, 1.5)
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "response_curves_comparison.png", dpi=150)
    plt.close(fig)


def plot_phase_portrait(histories: dict, out_dir: Path) -> None:
    """Plot 2: фазовый портрет (Ca, g_eff) для dynamic-веток."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, variant in zip(axes, ["linear_dynamic", "hill_dynamic"]):
        h = histories[variant]
        ca_mean_t = h["ca"].mean(axis=1)
        g_eff_mean_t = h["g_eff"].mean(axis=1)
        # Прореживание: 400k точек избыточны, оставим ~4000
        stride = max(1, len(ca_mean_t) // 4000)
        xs = ca_mean_t[::stride]
        ys = g_eff_mean_t[::stride]
        colours = np.arange(len(xs))

        ax.plot(xs, ys, "-", linewidth=0.4, alpha=0.4, color="grey")
        sc = ax.scatter(xs, ys, c=colours, cmap="viridis", s=8)
        fig.colorbar(sc, ax=ax, label="время (прореженный шаг)")

        ax.set_xlabel(r"средний $Ca^{2+}$ по доменам")
        ax.set_title(LABELS[variant])
        ax.grid(alpha=0.3)
    axes[0].set_ylabel(r"средний $g_{\mathrm{eff}}$")
    fig.suptitle("Фазовый портрет ($Ca^{2+}$, $g_{\\mathrm{eff}}$): обе формы",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "phase_portrait_ca_geff.png", dpi=150)
    plt.close(fig)


def plot_ca_std_timeseries(histories: dict, out_dir: Path) -> None:
    """Plot 3: std(Ca) по астроцитам во времени, 3 кривые."""
    time_s = np.arange(N_STEPS) * DT_MS / 1000.0
    # Прореживание для PNG
    stride = max(1, N_STEPS // 5000)

    fig, ax = plt.subplots(figsize=(11, 5))
    for variant in ["linear_static", "linear_dynamic", "hill_dynamic"]:
        h = histories[variant]
        ca_std = h["ca"].std(axis=1, ddof=0)
        ax.plot(time_s[::stride], ca_std[::stride],
                color=COLORS[variant], linewidth=1.1,
                label=LABELS[variant], alpha=0.85)

    for x in PHASE_LINES_S:
        ax.axvline(x, color="black", linestyle="--", linewidth=0.5, alpha=0.5)
    # Подписи фаз
    phase_labels = ["pattern_A", "pattern_B", "pattern_A", "silence"]
    phase_starts = [0, 10, 20, 30]
    for label, start in zip(phase_labels, phase_starts):
        ax.text(start + 5, ax.get_ylim()[1] * 0.95 if ax.get_ylim()[1] > 0 else 0.05,
                label, ha="center", fontsize=9, alpha=0.6)

    ax.set_xlabel("Время (с)")
    ax.set_ylabel(r"std$(Ca^{2+})$ по 16 астроцитам")
    ax.set_title("Изоляция доменов во времени: std кальция между астроцитами")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "ca_std_timeseries.png", dpi=150)
    plt.close(fig)


def plot_alpha_vs_jgap_bar(aggregated: dict, out_dir: Path) -> None:
    """Plot 4: α·⟨a⟩ vs ⟨|J_gap|⟩ для трёх конфигураций (steady-state)."""
    alpha_val = 10.0  # из baseline.yaml
    variants = ["linear_static", "linear_dynamic", "hill_dynamic"]
    n = len(variants)

    alpha_a = []
    j_gap_abs = []
    ratios = []
    for v in variants:
        m = aggregated["results"][v]
        alpha_a.append(alpha_val * m["a_astro_mean_steady"])
        j_gap_abs.append(m["j_gap_mean_abs_steady"])
        ratios.append(m["alpha_a_to_jgap_ratio"])

    x = np.arange(n)
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    bars_alpha = ax.bar(x - width / 2, alpha_a, width,
                        label=r"$\alpha \cdot \langle a_{\mathrm{astro}}\rangle$ (steady)",
                        color="#534AB7", alpha=0.85)
    bars_jgap = ax.bar(x + width / 2, j_gap_abs, width,
                       label=r"$\langle |J_{\mathrm{gap}}| \rangle$ (steady)",
                       color="#D85A30", alpha=0.85)

    ax.set_xticks(x)
    xtick_labels = []
    for v, r in zip(variants, ratios):
        if r is None:
            ratio_str = "n/a"
        elif r > 1e4:
            ratio_str = f"{r:.0f}"
        else:
            ratio_str = f"{r:.1f}"
        xtick_labels.append(f"{v}\nratio = {ratio_str}")
    ax.set_xticklabels(xtick_labels, fontsize=9)

    ax.set_ylabel("Значение (логарифмическая ось)")
    ax.set_yscale("log")
    ax.set_title(r"$\alpha \cdot \langle a \rangle$ vs $\langle |J_{\mathrm{gap}}| \rangle$ "
                 "в steady-state (25–30 с)")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, axis="y", which="both")

    # Подписи значений на барах
    for bars in (bars_alpha, bars_jgap):
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.annotate(f"{h:.3g}",
                            xy=(b.get_x() + b.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "alpha_vs_jgap_bar.png", dpi=150)
    plt.close(fig)


def plot_ca_per_domain_timeseries(histories: dict, out_dir: Path) -> None:
    """Plot 5: 3 субграфика, на каждом 16 кривых ca_history[:, i]."""
    time_s = np.arange(N_STEPS) * DT_MS / 1000.0
    stride = max(1, N_STEPS // 6000)

    variants = ["linear_static", "linear_dynamic", "hill_dynamic"]
    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    for ax, variant in zip(axes, variants):
        h = histories[variant]
        ca = h["ca"]
        n_astro = ca.shape[1]
        cmap = plt.get_cmap("tab20")
        for i in range(n_astro):
            ax.plot(time_s[::stride], ca[::stride, i],
                    color=cmap(i % 20), linewidth=0.7, alpha=0.85)
        for x in PHASE_LINES_S:
            ax.axvline(x, color="black", linestyle="--", linewidth=0.4, alpha=0.4)
        ax.axhline(0.3, color="#A32D2D", linestyle=":", linewidth=0.6,
                   alpha=0.6, label="Ca_threshold = 0.3")
        ax.set_ylabel(r"$Ca^{2+}$")
        ax.set_title(LABELS[variant])
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Время (с)")
    fig.suptitle("Динамика $Ca^{2+}$ по 16 астроцитам — три конфигурации",
                 fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "ca_per_domain_timeseries.png", dpi=150)
    plt.close(fig)


def main() -> None:
    json_path = OUT_DIR / "aggregated_metrics.json"
    if not json_path.exists():
        raise FileNotFoundError(
            f"{json_path} не найден. Сначала запусти "
            f"scripts/etap_6_dyn_gap_analysis.py."
        )
    aggregated = json.loads(json_path.read_text(encoding="utf-8"))

    # 1. Аналитика (HDF5 не нужен)
    plot_response_curves(OUT_DIR)
    print("[OK] response_curves_comparison.png")

    # 2-5: загружаем истории один раз
    histories = {
        v: _load_history(v)
        for v in ["linear_static", "linear_dynamic", "hill_dynamic"]
    }

    plot_phase_portrait(histories, OUT_DIR)
    print("[OK] phase_portrait_ca_geff.png")

    plot_ca_std_timeseries(histories, OUT_DIR)
    print("[OK] ca_std_timeseries.png")

    plot_alpha_vs_jgap_bar(aggregated, OUT_DIR)
    print("[OK] alpha_vs_jgap_bar.png")

    plot_ca_per_domain_timeseries(histories, OUT_DIR)
    print("[OK] ca_per_domain_timeseries.png")


if __name__ == "__main__":
    main()
