"""Генерация рисунков ВКР (раздел 4) из готовых результатов.

Строит из существующих JSON (без пересчёта сети):
  ris_4_1  — матрица точности CL split-MNIST (heatmap g00 | g10)
  ris_4_3  — DVS: сохранение информации Ca vs rate (late-oracle vs joint)
  ris_4_4  — DVS: автономная Ca-маршрутизация vs случайный уровень
  ris_4_5  — DVS: телеметрия w_eff под CL (плато, без насыщения)

Рис. 4.2 (Ca-сигнатуры, PCA) — отдельным скриптом vkr_ca_signatures.py
(нужен пересчёт из task_4_state).

Запуск:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m experiments.vkr_figures
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "vkr_images"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",   # поддержка кириллицы
    "font.size": 11,
    "axes.titlesize": 12,
    "figure.dpi": 150,
})


def _load(path: Path) -> dict:
    return json.load(open(path, encoding="utf-8"))


# ── Рис. 4.1 — матрица точности CL split-MNIST ───────────────────────────────

def fig_4_1() -> None:
    def mat(cfg: str) -> np.ndarray:
        d = _load(RES / "etap_cl" / cfg / "accuracy_matrix.json")
        return np.array(d["data"]["matrix"])

    m00, m10 = mat("cl_full_g00"), mat("cl_full_g10")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, m, title in [(axes[0], m00, "а) γ = 0 (без модуляции)"),
                         (axes[1], m10, "б) γ = 1 (астроцитарная модуляция)")]:
        masked = np.ma.masked_where(m < 0, m)
        cmap = plt.cm.YlGnBu.copy(); cmap.set_bad("#eaeaea")
        im = ax.imshow(masked, cmap=cmap, vmin=0, vmax=1, aspect="equal")
        for i in range(5):
            for j in range(5):
                if m[i, j] >= 0:
                    val = m[i, j]
                    ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                            color="white" if val > 0.55 else "black", fontsize=10)
        ax.set_xticks(range(5)); ax.set_yticks(range(5))
        ax.set_xticklabels([f"T{j}" for j in range(5)])
        ax.set_yticklabels([f"T{i}" for i in range(5)])
        ax.set_xlabel("тест на задаче j")
        ax.set_ylabel("обучена задача k")
        ax.set_title(title)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.04)
    cbar.set_label("точность")
    fig.suptitle("Матрица точности непрерывного обучения split-MNIST", y=1.02)
    fig.savefig(OUT / "ris_4_1_mnist_accuracy_matrix.png", bbox_inches="tight")
    plt.close(fig)
    print("  ris_4_1: forgetting нижнего треугольника — "
          f"γ=0 финал {m00[4][m00[4]>=0].tolist()}, γ=1 финал {m10[4][m10[4]>=0].tolist()}")


# ── Рис. 4.3 — DVS: сохранение информации Ca vs rate ─────────────────────────

def fig_4_3() -> None:
    orc = _load(RES / "etap_dvs" / "cl_final" / "oracle.json")
    st = _load(RES / "etap_dvs" / "single_task" / "results.json")
    ca_late = orc["ca"]["acc"] * 100
    rate_late = orc["rate"]["acc"] * 100
    ca_joint = st["readout_ca"]["test_acc"] * 100
    rate_joint = st["readout_rate"]["test_acc"] * 100

    fig, ax = plt.subplots(figsize=(6.2, 4.6))
    x = np.arange(2); w = 0.36
    late = [ca_late, rate_late]; joint = [ca_joint, rate_joint]
    b1 = ax.bar(x - w/2, late, w, label="late-oracle (после CL)", color="#2a7ab9")
    b2 = ax.bar(x + w/2, joint, w, label="joint-потолок (single-task)", color="#9ec9e8")
    ax.axhline(10, ls="--", color="grey", lw=1)
    ax.text(1.4, 11.5, "случайный уровень (10 кл.) = 10 %", color="grey", fontsize=9)
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                    f"{b.get_height():.1f}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(["Ca-ридаут", "rate-ридаут"])
    ax.set_ylabel("точность (10 классов), %"); ax.set_ylim(0, 75)
    ax.legend(loc="upper right", fontsize=9)
    ax.set_title("Сохранение информации под CL (DvsGesture)")
    fig.savefig(OUT / "ris_4_3_dvs_ca_vs_rate.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ris_4_3: Ca {ca_late:.1f}≈{ca_joint:.1f}; rate {rate_late:.1f}<{rate_joint:.1f}")


# ── Рис. 4.4 — DVS: автономная Ca-маршрутизация ──────────────────────────────

def fig_4_4() -> None:
    r10 = _load(RES / "etap_dvs" / "cl_final" / "routing.json")
    r00 = _load(RES / "etap_dvs" / "cl_final_g00" / "routing.json")
    g10 = r10["overall"] * 100; g00 = r00["overall"] * 100
    chance = 20.0

    fig, ax = plt.subplots(figsize=(5.6, 4.6))
    labels = ["g10 (γ=1)", "g00 (γ=0)", "случайный\nуровень"]
    vals = [g10, g00, chance]
    colors = ["#2a7ab9", "#7fb04f", "#bbbbbb"]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+1,
                f"{b.get_height():.1f}%", ha="center", fontsize=10)
    ax.annotate(f"≈ {g10/chance:.1f}× над случайным",
                xy=(0, g10), xytext=(0.5, g10+10), fontsize=9,
                arrowprops=dict(arrowstyle="->", color="grey"))
    ax.set_ylabel("routing accuracy (5 задач), %"); ax.set_ylim(0, 75)
    ax.set_title("Автономная маршрутизация по Ca-контексту (DvsGesture)")
    fig.savefig(OUT / "ris_4_4_dvs_routing.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ris_4_4: g10 {g10:.1f}% ≈ g00 {g00:.1f}%, chance {chance}% ({g10/chance:.1f}×)")


# ── Рис. 4.5 — DVS: телеметрия w_eff под CL ──────────────────────────────────

def fig_4_5() -> None:
    def wmax(cfg: str) -> list[float]:
        m = _load(RES / "etap_dvs" / cfg / "cl_monitor.json")
        return [t["w_eff_max"] for t in m["per_task"]]

    w10, w00 = wmax("cl_final"), wmax("cl_final_g00")
    tasks = list(range(len(w10)))
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    ax.plot(tasks, w10, "-o", color="#2a7ab9", label="γ = 1 (модуляция)")
    ax.plot(tasks, w00, "-s", color="#7fb04f", label="γ = 0 (без модуляции)")
    ax.axhline(1.99, ls="--", color="crimson", lw=1)
    ax.text(0.05, 2.02, "порог насыщения w_eff = 1.99", color="crimson", fontsize=9)
    ax.set_xticks(tasks); ax.set_xticklabels([f"T{t}" for t in tasks])
    ax.set_xlabel("задача непрерывного обучения")
    ax.set_ylabel("max w_eff"); ax.set_ylim(0, 2.2)
    ax.legend(loc="lower right", fontsize=9)
    ax.set_title("Телеметрия эффективного веса под CL (DvsGesture)")
    fig.savefig(OUT / "ris_4_5_dvs_weff_telemetry.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ris_4_5: γ=1 we_max {w10} (плато ≤1.97); γ=0 {w00}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("Генерация рисунков ВКР → results/vkr_images/")
    fig_4_1(); fig_4_3(); fig_4_4(); fig_4_5()
    print("Готово. Рис. 4.2 (Ca-сигнатуры) — vkr_ca_signatures.py")


if __name__ == "__main__":
    main()
