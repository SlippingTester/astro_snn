"""Рис. 4.2 ВКР — Ca-сигнатуры задач split-MNIST, 3 варианта на выбор.

Источник: per-domain АБСОЛЮТНАЯ Ca (steady-state после обучения каждой задачи),
`etap_cl/cl_full_{g00,g10}/task_k_per_domain.json` — по 5 векторов (196-dim) на
конфиг. Это та самая величина, что даёт дивергенцию ×1.77 (g00=1.76 / g10=3.11),
в отличие от dCa-за-200мс (γ-инвариантна, кластеров нет).

Варианты:
  a) тепловые карты межзадачных Ca-расстояний (5×5, g00 | g10)
  b) бар средней межзадачной дивергенции (g00 vs g10, ×1.77)
  c) геометрия 5 центроидов задач (PCA, g00 vs g10 на общих осях)

Запуск (мгновенно, без GPU):
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m experiments.vkr_fig42
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "vkr_images"
OUT.mkdir(parents=True, exist_ok=True)

N_TASKS = 5
TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "figure.dpi": 150})


def load_sig(cfg: str) -> np.ndarray:
    """5 per-domain абсолютных Ca-векторов (по задачам)."""
    sig = []
    for k in range(N_TASKS):
        d = json.load(open(RES / "etap_cl" / cfg / f"task_{k}_per_domain.json",
                           encoding="utf-8"))
        sig.append(np.array(d["data"]["per_domain"]["ca"], dtype=np.float64))
    return np.array(sig)


def dist_matrix(sig: np.ndarray) -> np.ndarray:
    D = np.zeros((N_TASKS, N_TASKS))
    for i in range(N_TASKS):
        for j in range(N_TASKS):
            D[i, j] = np.linalg.norm(sig[i] - sig[j])
    return D


def mean_div(D: np.ndarray) -> float:
    return float(np.mean([D[i, j] for i in range(N_TASKS)
                          for j in range(i + 1, N_TASKS)]))


# ── Вариант a) тепловые карты расстояний ─────────────────────────────────────

def variant_a(s00, s10):
    D00, D10 = dist_matrix(s00), dist_matrix(s10)
    vmax = max(D00.max(), D10.max())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, D, title in [(axes[0], D00, f"а) γ=0 (средн. {mean_div(D00):.2f})"),
                         (axes[1], D10, f"б) γ=1 (средн. {mean_div(D10):.2f})")]:
        im = ax.imshow(D, cmap="magma", vmin=0, vmax=vmax)
        for i in range(N_TASKS):
            for j in range(N_TASKS):
                ax.text(j, i, f"{D[i, j]:.1f}", ha="center", va="center",
                        color="white" if D[i, j] < vmax*0.6 else "black",
                        fontsize=9)
        ax.set_xticks(range(N_TASKS)); ax.set_yticks(range(N_TASKS))
        ax.set_xticklabels([f"T{j}" for j in range(N_TASKS)])
        ax.set_yticklabels([f"T{i}" for i in range(N_TASKS)])
        ax.set_title(title)
    cbar = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.04)
    cbar.set_label("L2-расстояние Ca-сигнатур")
    fig.suptitle(f"Межзадачные расстояния Ca-сигнатур (split-MNIST), "
                 f"×{mean_div(D10)/mean_div(D00):.2f}", y=1.02)
    fig.savefig(OUT / "ris_4_2a_ca_distance_heatmaps.png", bbox_inches="tight")
    plt.close(fig)


# ── Вариант b) бар дивергенции ───────────────────────────────────────────────

def variant_b(s00, s10):
    d00, d10 = mean_div(dist_matrix(s00)), mean_div(dist_matrix(s10))
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    bars = ax.bar(["γ=0\n(без модуляции)", "γ=1\n(модуляция)"], [d00, d10],
                  color=["#7fb04f", "#2a7ab9"], width=0.55)
    for b in bars:
        ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.05,
                f"{b.get_height():.2f}", ha="center", fontsize=11)
    ax.annotate("", xy=(1, d10), xytext=(1, d00),
                arrowprops=dict(arrowstyle="<->", color="crimson"))
    ax.text(1.08, (d00+d10)/2, f"×{d10/d00:.2f}", color="crimson", fontsize=12,
            va="center")
    ax.set_ylabel("средняя межзадачная Ca-дивергенция")
    ax.set_ylim(0, d10*1.25)
    ax.set_title("Геометрия Ca-сигнатур: усиление модуляцией γ")
    fig.savefig(OUT / "ris_4_2b_ca_divergence_bar.png", bbox_inches="tight")
    plt.close(fig)


# ── Вариант c) геометрия центроидов ──────────────────────────────────────────

def variant_c(s00, s10):
    allsig = np.vstack([s00, s10])
    xy = PCA(n_components=2).fit_transform(allsig)
    xy00, xy10 = xy[:N_TASKS], xy[N_TASKS:]
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for k in range(N_TASKS):
        ax.scatter(*xy00[k], marker="x", s=120, c=COLORS[k], linewidths=2.5)
        ax.scatter(*xy10[k], marker="o", s=130, c=COLORS[k],
                   edgecolors="black", linewidths=0.8)
        ax.plot([xy00[k, 0], xy10[k, 0]], [xy00[k, 1], xy10[k, 1]],
                ls=":", c=COLORS[k], lw=0.8, alpha=0.5)
    # легенда: задачи + маркеры конфигов
    from matplotlib.lines import Line2D
    task_h = [Line2D([0], [0], marker="o", ls="", mfc=COLORS[k], mec="k",
              label=f"T{k} {TASK_CLASSES[k]}") for k in range(N_TASKS)]
    cfg_h = [Line2D([0], [0], marker="x", ls="", mec="grey", color="grey",
             label="γ=0", mew=2),
             Line2D([0], [0], marker="o", ls="", mfc="grey", mec="k",
             label="γ=1")]
    leg1 = ax.legend(handles=task_h, loc="upper left", fontsize=8)
    ax.add_artist(leg1)
    ax.legend(handles=cfg_h, loc="lower right", fontsize=9)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    d00, d10 = mean_div(dist_matrix(s00)), mean_div(dist_matrix(s10))
    ax.set_title(f"Геометрия Ca-сигнатур задач (PCA центроидов), "
                 f"×{d10/d00:.2f}")
    fig.savefig(OUT / "ris_4_2c_ca_centroid_geometry.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    s00, s10 = load_sig("cl_full_g00"), load_sig("cl_full_g10")
    d00 = mean_div(dist_matrix(s00)); d10 = mean_div(dist_matrix(s10))
    print(f"Per-domain абс. Ca дивергенция: g00={d00:.3f} g10={d10:.3f} "
          f"×{d10/d00:.2f}")
    variant_a(s00, s10); variant_b(s00, s10); variant_c(s00, s10)
    print("Сохранены: ris_4_2a_ca_distance_heatmaps.png, "
          "ris_4_2b_ca_divergence_bar.png, ris_4_2c_ca_centroid_geometry.png")


if __name__ == "__main__":
    main()
