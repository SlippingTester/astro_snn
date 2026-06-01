"""Графики sweep по τ_decay (Этап 5.1, B3).

Читает results/etap_5_mgluR/tau_sweep.json и строит 4 PNG в той же
директории:
  1. tau_sweep_recovery_curves.png      — масштабирование `exp(-Δt/τ)`;
  2. tau_sweep_tradeoff.png             — двусторонний trade-off памяти;
  3. tau_sweep_empirical_validation.png — заданная vs восстановленная τ;
  4. tau_sweep_canonical_metrics.png    — устойчивость canonical-метрик.

Запуск:
    .venv/Scripts/python scripts/etap_5_1_tau_sweep_plots.py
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

import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np


OUT_DIR = ROOT / "results" / "etap_5_mgluR"
SWEEP_JSON = OUT_DIR / "tau_sweep.json"

# Палитра для пяти τ_decay (от короткой к длинной).
TAU_COLORS = {
    500:  "#888780",
    1000: "#0F6E56",
    2000: "#534AB7",   # каноническая точка
    4000: "#D85A30",
    8000: "#A32D2D",
}


def _fit_kappa(silences_s: np.ndarray, ratios: np.ndarray,
               tau_decay_ms: float) -> float:
    """Калибровочный κ для модели recovery_ratio(s) = 1 + κ·exp(-s/τ).

    Линейная регрессия в (y-1) ↔ x с зафиксированным intercept = 0:
    κ = Σ(y_i - 1)·x_i / Σ x_i², где x_i = exp(-s_i*1000/τ).
    """
    x = np.exp(-silences_s * 1000.0 / tau_decay_ms)
    y_minus_1 = ratios - 1.0
    denom = (x ** 2).sum()
    if denom <= 0:
        return 0.0
    return float((y_minus_1 * x).sum() / denom)


def plot_recovery_curves(sweep: dict, out_dir: Path) -> None:
    """График 1: масштабирование recovery_ratio(Δt) по τ_decay.

    Аналитика рисуется только в диапазоне измерений [2, 12] с —
    экстраполяция до Δt=0 неинформативна (модель `1 + κe⁻ᵗ/τ` плохо
    приближает функциональный отклик при малых Δt и коротких τ).
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    # Стартуем аналитику от 2 с — в зоне, где наблюдения существуют.
    silence_fine = np.linspace(2.0, 12.0, 200)

    for point in sweep["results"]:
        tau = point["tau_decay_ms"]
        color = TAU_COLORS.get(tau, "black")
        # Точки наблюдения
        silences = []
        ratios = []
        for s in [3, 6, 10]:
            entry = point["a_test"][f"silence_{s}s"]
            r = entry["e_rate_ratio"]
            if r is not None:
                silences.append(s)
                ratios.append(r)
        silences = np.array(silences, dtype=np.float64)
        ratios = np.array(ratios, dtype=np.float64)

        ax.scatter(
            silences, ratios, color=color, s=90, zorder=5,
            edgecolors="white", linewidths=0.8,
        )

        # Аналитика: y = 1 + κ·exp(-Δt/τ), κ из least-squares (по 3 точкам).
        kappa = _fit_kappa(silences, ratios, float(tau))
        analytic = 1.0 + kappa * np.exp(-silence_fine * 1000.0 / tau)
        ax.plot(
            silence_fine, analytic, color=color,
            linewidth=1.4, alpha=0.85,
            label=f"τ_decay = {tau} мс  (κ_fit = {kappa:.3f})",
        )

    ax.axhline(1.0, color="black", linestyle=":", linewidth=0.7, alpha=0.5)
    ax.set_xlabel("Длина паузы Δt (с)")
    ax.set_ylabel(r"recovery_ratio = $e_{\mathrm{rate}}(\phi_3) / e_{\mathrm{rate}}(\phi_1)$")
    ax.set_title("Масштабирование recovery_ratio по τ_decay\n"
                 r"(точки — наблюдение, кривые — $1 + \kappa\cdot e^{-\Delta t/\tau}$)")
    ax.set_xticks([2, 3, 6, 10, 12])
    ax.set_xlim(2, 12)
    ax.set_ylim(0.97, 1.37)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "tau_sweep_recovery_curves.png", dpi=150)
    plt.close(fig)


def plot_tradeoff(sweep: dict, out_dir: Path) -> None:
    """График 2: trade-off (полезная память vs интерференция)."""
    taus = np.array([p["tau_decay_ms"] for p in sweep["results"]], dtype=float)
    recovery_3s = np.array([
        p["a_test"]["silence_3s"]["e_rate_ratio"] for p in sweep["results"]
    ])
    interference = np.array([
        p["canonical"]["interference_A_to_B"] for p in sweep["results"]
    ])

    fig, ax_left = plt.subplots(figsize=(10, 6))
    ax_right = ax_left.twinx()

    line1 = ax_left.plot(
        taus, recovery_3s, marker="o", color="#534AB7",
        linewidth=2.0, markersize=10, label="recovery_ratio @ silence=3 с (полезность)",
    )
    line2 = ax_right.plot(
        taus, interference, marker="D", color="#D85A30",
        linewidth=2.0, markersize=10, label="interference_A→B (цена)",
    )

    ax_left.set_xscale("log")
    ax_left.set_xticks(taus)
    ax_left.set_xticklabels([f"{int(t)}" for t in taus])
    ax_left.set_xlabel(r"$\tau_{\mathrm{decay}}$ (мс, лог. шкала)")
    ax_left.set_ylabel("recovery_ratio @ silence=3 с (полезность памяти)",
                       color="#534AB7")
    ax_right.set_ylabel(r"$\langle a_{\mathrm{astro}}\rangle$, "
                        "первые 2 с phase B (цена)",
                        color="#D85A30")
    ax_left.tick_params(axis="y", labelcolor="#534AB7")
    ax_right.tick_params(axis="y", labelcolor="#D85A30")
    ax_left.axvline(2000, color="black", linestyle="--", linewidth=0.7,
                    alpha=0.5, label="τ = 2000 (baseline)")
    ax_left.set_title("Trade-off: полезная память vs интерференция между паттернами")
    ax_left.grid(alpha=0.3, which="both")
    lines = line1 + line2
    ax_left.legend(lines, [l.get_label() for l in lines], loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "tau_sweep_tradeoff.png", dpi=150)
    plt.close(fig)


def plot_empirical_validation(sweep: dict, out_dir: Path) -> None:
    """График 3: заданная τ_decay vs восстановленная (точность параметризации)."""
    points = sweep["results"]
    taus_target = np.array([p["tau_decay_ms"] for p in points], dtype=float)
    taus_emp_mean = np.array([
        p["derived"]["tau_decay_emp_mean_ms"]
        if p["derived"]["tau_decay_emp_mean_ms"] is not None
        else np.nan
        for p in points
    ])
    # Error bar — половина разницы между двумя оценками (по разным парам).
    err_bars = []
    for p in points:
        t36 = p["derived"]["tau_decay_emp_36_ms"]
        t610 = p["derived"]["tau_decay_emp_610_ms"]
        if t36 is None or t610 is None:
            err_bars.append(0.0)
        else:
            err_bars.append(abs(t36 - t610) / 2.0)
    err_bars = np.array(err_bars)

    rel_errors = []
    for p in points:
        re = p["derived"]["relative_error_pct"]
        if re is not None:
            rel_errors.append(abs(re))
    mean_abs_rel_error = float(np.mean(rel_errors)) if rel_errors else float("nan")

    fig, ax = plt.subplots(figsize=(8.5, 7))
    diag = np.array([min(taus_target) * 0.5, max(taus_target) * 2.0])
    ax.plot(diag, diag, color="black", linestyle="--", linewidth=0.8,
            label="y = x (идеальное восстановление)", alpha=0.6)

    ax.errorbar(
        taus_target, taus_emp_mean, yerr=err_bars,
        fmt="o", color="#534AB7", markersize=10, capsize=5, linewidth=1.5,
        label=f"наблюдение (±½|τ₃₆ − τ₆₁₀|)",
    )
    for t, te in zip(taus_target, taus_emp_mean):
        if not np.isnan(te):
            ax.annotate(
                f"τ_set={int(t)}\nτ_emp={te:.0f}",
                xy=(t, te), xytext=(10, -20), textcoords="offset points",
                fontsize=8, alpha=0.85,
            )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Заданное $\tau_{\mathrm{decay}}$ (мс)")
    ax.set_ylabel(r"Восстановленное $\tau_{\mathrm{decay}}^{\mathrm{emp}}$ (мс)")
    ax.set_title("Эмпирическая валидация τ_decay\n"
                 f"(средняя |Δ| / τ = {mean_abs_rel_error:.2f} % по 5 точкам)")
    ax.set_xticks(taus_target)
    ax.set_xticklabels([f"{int(t)}" for t in taus_target])
    ax.set_yticks(taus_target)
    ax.set_yticklabels([f"{int(t)}" for t in taus_target])
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(out_dir / "tau_sweep_empirical_validation.png", dpi=150)
    plt.close(fig)


def plot_canonical_metrics(sweep: dict, out_dir: Path) -> None:
    """График 4 (опц.): устойчивость canonical-метрик к τ_decay."""
    points = sweep["results"]
    taus = np.array([p["tau_decay_ms"] for p in points], dtype=float)
    e_rate = np.array([p["canonical"]["e_rate_hz"] for p in points])
    interference = np.array([p["canonical"]["interference_A_to_B"] for p in points])
    a_astro_steady = np.array([p["canonical"]["a_astro_mean_steady"] for p in points])

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, ys, ylabel, color, title in [
        (axes[0], e_rate, "E-rate (Гц)", "#534AB7", "Спайковая активность"),
        (axes[1], interference, "interference A→B", "#D85A30", "Интерференция (рост)"),
        (axes[2], a_astro_steady, "a_astro_mean_steady", "#0F6E56", "a_astro в steady"),
    ]:
        ax.plot(taus, ys, marker="o", color=color, linewidth=1.8, markersize=9)
        ax.set_xscale("log")
        ax.set_xticks(taus)
        ax.set_xticklabels([f"{int(t)}" for t in taus])
        ax.axvline(2000, color="black", linestyle="--", linewidth=0.6, alpha=0.4)
        ax.set_xlabel(r"$\tau_{\mathrm{decay}}$ (мс)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.3, which="both")

    fig.suptitle("Canonical-метрики vs τ_decay", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "tau_sweep_canonical_metrics.png", dpi=150)
    plt.close(fig)


def main() -> None:
    if not SWEEP_JSON.exists():
        raise FileNotFoundError(
            f"{SWEEP_JSON} не найден. Сначала запусти "
            f"scripts/etap_5_1_tau_sweep.py."
        )
    sweep = json.loads(SWEEP_JSON.read_text(encoding="utf-8"))

    plot_recovery_curves(sweep, OUT_DIR)
    print("[OK] tau_sweep_recovery_curves.png")

    plot_tradeoff(sweep, OUT_DIR)
    print("[OK] tau_sweep_tradeoff.png")

    plot_empirical_validation(sweep, OUT_DIR)
    print("[OK] tau_sweep_empirical_validation.png")

    plot_canonical_metrics(sweep, OUT_DIR)
    print("[OK] tau_sweep_canonical_metrics.png")


if __name__ == "__main__":
    main()
