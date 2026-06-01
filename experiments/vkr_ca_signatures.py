"""Рис. 4.2 ВКР — Ca-сигнатуры задач split-MNIST (PCA-проекция, g00 | g10).

Пересчитывает per-sample dCa-сигнатуры (градиент Ca за 200мс, mode B reset) на
финальных весах task_4_state, по 20 образцов на задачу, для γ=0 и γ=1. Проецирует
в 2D через PCA, раскрашивает по задаче. Аннотирует межкластерную дивергенцию
(средняя попарная L2 центроидов в исходном пространстве) — для контроля ×1.77.

Честность: проекция показывается как есть; перекрытие задач не «улучшается».

Запуск (нужен GPU, ~10-15 мин):
    PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe -m experiments.vkr_ca_signatures
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RES = ROOT / "results"
OUT = RES / "vkr_images"
OUT.mkdir(parents=True, exist_ok=True)

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from data.mnist_split import SplitMNIST

T_WINDOW_MS = 200.0
N_BANK      = 20
N_TASKS     = 5
SEED        = 42
RATE_MIN, RATE_MAX = 10.0, 115.0
TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
CONFIGS = {"g00": ("cl_full_g00", 0.0), "g10": ("cl_full_g10", 1.0)}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                     "figure.dpi": 150})


def load_state(model, config_dir: str, device: str) -> None:
    pt = RES / "etap_cl" / config_dir / "task_4_state.pt"
    data = torch.load(pt, map_location="cpu", weights_only=True)
    sd = model.state_dict(); sd_new = {}
    for k, ref in sd.items():
        v = data.get(k, ref)
        if not isinstance(v, torch.Tensor):
            v = torch.tensor(v, dtype=ref.dtype)
        sd_new[k] = v.to(dtype=ref.dtype, device=device)
    model.load_state_dict(sd_new, strict=True)


def collect_signatures(config_dir: str, gamma: float, device: str):
    cfg = yaml.safe_load(open(ROOT / "configs" / "cl_mnist_28_sweet.yaml"))
    cfg["runtime"]["device"] = device
    cfg["astrocytes"]["gamma"] = gamma
    cfg["monitoring"]["enabled"] = False
    dt = float(cfg["simulation"]["dt"])
    n_steps = int(round(T_WINDOW_MS / dt))

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device); model.eval()
    load_state(model, config_dir, device)

    splits = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=SEED)
    enc = PoissonEncoder(rate_min=RATE_MIN, rate_max=RATE_MAX, dt=dt)
    rng = torch.Generator(device="cpu").manual_seed(SEED + 99)

    sigs, labels = [], []
    for k in range(N_TASKS):
        imgs, _ = splits.get_train(k)
        for i in range(min(N_BANK, len(imgs))):
            model.reset()
            ca0 = model.astrocytes.ca.detach().cpu().numpy().copy()
            spikes = enc.encode(imgs[i].float(), T_ms=T_WINDOW_MS,
                                generator=rng).to(device)
            with torch.no_grad():
                for t in range(n_steps):
                    model.step(spikes[t], learn=False)
            ca1 = model.astrocytes.ca.detach().cpu().numpy()
            sigs.append((ca1 - ca0).astype(np.float32)); labels.append(k)
    return np.array(sigs), np.array(labels)


def divergence(sigs: np.ndarray, labels: np.ndarray) -> float:
    cent = np.array([sigs[labels == k].mean(0) for k in range(N_TASKS)])
    l2 = [np.linalg.norm(cent[i] - cent[j])
          for i in range(N_TASKS) for j in range(i + 1, N_TASKS)]
    return float(np.mean(l2))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Рис. 4.2 — Ca-сигнатуры split-MNIST (device={device})")

    data = {}
    for key, (cdir, gamma) in CONFIGS.items():
        print(f"  [{key}] сбор сигнатур (γ={gamma})...", flush=True)
        sigs, labels = collect_signatures(cdir, gamma, device)
        data[key] = (sigs, labels, divergence(sigs, labels))
        print(f"    дивергенция центроидов = {data[key][2]:.3f}", flush=True)

    ratio = data["g10"][2] / data["g00"][2] if data["g00"][2] else float("nan")
    print(f"  отношение g10/g00 = {ratio:.2f} (ожидание Этапа 9 ×1.77)")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, key, title in [(axes[0], "g00", "а) γ = 0"),
                           (axes[1], "g10", "б) γ = 1")]:
        sigs, labels, div = data[key]
        pca = PCA(n_components=2)
        xy = pca.fit_transform(sigs)
        for k in range(N_TASKS):
            m = labels == k
            ax.scatter(xy[m, 0], xy[m, 1], s=28, c=COLORS[k],
                       label=f"T{k} {TASK_CLASSES[k]}", alpha=0.8,
                       edgecolors="white", linewidths=0.4)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
        ax.set_title(f"{title}  (дивергенция {div:.2f})")
    axes[1].legend(loc="best", fontsize=8, framealpha=0.9)
    fig.suptitle("Кальциевые сигнатуры задач split-MNIST (PCA-проекция dCa)",
                 y=1.02)
    fig.savefig(OUT / "ris_4_2_mnist_ca_signatures.png", bbox_inches="tight")
    plt.close(fig)
    print(f"  ris_4_2 сохранён. ratio g10/g00 = {ratio:.2f}")


if __name__ == "__main__":
    main()
