"""Heatmap активации астроцитарных доменов: split-MNIST + DvsGesture.

Разворачивает per-domain Ca в 2D-сетку (block2d row-major: di*dside+dj):
  split-MNIST: 196 доменов → 14×14, из task_k_per_domain.json (γ=1)
  DvsGesture:  256 доменов → 16×16, из final_test_ca.npy (γ=1), среднее по задаче

Картинка для наглядности (не нумерованный рисунок ВКР).

Запуск:
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m experiments.vkr_domain_heatmap
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
OUT = RES / "vkr_images"
OUT.mkdir(parents=True, exist_ok=True)

MNIST_TASKS = {0: "0,1", 1: "2,3", 2: "4,5", 3: "6,7", 4: "8,9"}
DVS_TASKS = {0: (2, 3), 1: (4, 5), 2: (6, 7), 3: (8, 9), 4: (10, 11)}
DVS_NAMES = {0: "wave", 1: "R-arm CW/CCW", 2: "L-arm CW/CCW",
             3: "roll/drums", 4: "guitar/other"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "figure.dpi": 150})


def mnist_fields() -> list[np.ndarray]:
    fields = []
    for k in range(5):
        d = json.load(open(RES / "etap_cl" / "cl_full_g10" /
                           f"task_{k}_per_domain.json", encoding="utf-8"))
        ca = np.array(d["data"]["per_domain"]["ca"], dtype=np.float64)
        side = int(round(len(ca) ** 0.5))
        fields.append(ca.reshape(side, side))
    return fields


def dvs_fields() -> list[np.ndarray]:
    ca = np.load(RES / "etap_dvs" / "cl_final" / "repr" / "final_test_ca.npy")
    y = np.load(RES / "etap_dvs" / "cl_final" / "repr" / "final_test_y.npy")
    side = int(round(ca.shape[1] ** 0.5))
    fields = []
    for k in range(5):
        m = np.isin(y, DVS_TASKS[k])
        fields.append(ca[m].mean(0).reshape(side, side))
    return fields


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    mn, dv = mnist_fields(), dvs_fields()
    mn_vmax = max(f.max() for f in mn)
    dv_vmax = max(f.max() for f in dv)
    cmap = "inferno"

    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.8))
    for k in range(5):
        im_m = axes[0, k].imshow(mn[k], cmap=cmap, vmin=0, vmax=mn_vmax,
                                 interpolation="nearest")
        axes[0, k].set_title(f"T{k}  ({MNIST_TASKS[k]})", fontsize=10)
        im_d = axes[1, k].imshow(dv[k], cmap=cmap, vmin=0, vmax=dv_vmax,
                                 interpolation="nearest")
        axes[1, k].set_title(f"T{k}  {DVS_NAMES[k]}", fontsize=9)
        for ax in (axes[0, k], axes[1, k]):
            ax.set_xticks([]); ax.set_yticks([])

    axes[0, 0].set_ylabel("split-MNIST\n(14×14 доменов)", fontsize=11)
    axes[1, 0].set_ylabel("DvsGesture\n(16×16 доменов)", fontsize=11)
    fig.colorbar(im_m, ax=axes[0, :].tolist(), fraction=0.015, pad=0.02,
                 label="[Ca²⁺]")
    fig.colorbar(im_d, ax=axes[1, :].tolist(), fraction=0.015, pad=0.02,
                 label="[Ca²⁺]")
    fig.suptitle("Активация астроцитарных доменов по задачам (γ=1)",
                 fontsize=14, y=0.98)
    fig.savefig(OUT / "extra_domain_activation_heatmaps.png",
                bbox_inches="tight")
    plt.close(fig)
    print(f"  MNIST Ca max по задачам: {[round(float(f.max()),2) for f in mn]}")
    print(f"  DVS   Ca max по задачам: {[round(float(f.max()),2) for f in dv]}")
    print(f"  Сохранено: {OUT/'extra_domain_activation_heatmaps.png'}")


if __name__ == "__main__":
    main()
