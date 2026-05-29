"""PATCH-CL-11: Full-pipeline accuracy — gradient routing × per-task decoder.

Цель: честное сравнение с cumulative oracle (10-class accuracy).
Routing-only accuracy (5-class, CL-09) несопоставима с oracle (10-class).

Цепочка: gradient routing → predicted task k_hat → per-task decoder → класс.

Считается для K=1 (single-shot) и K=3 (усреднение 3 независимых замеров).

Ожидание:
  K=1 full-pipeline ≈ routing_acc(K=1) × decoder_acc ≈ 0.72 × 0.96 ≈ 0.69
  K=3 full-pipeline ≈ routing_acc(K=3) × decoder_acc ≈ 0.90 × 0.96 ≈ 0.86

Сравнение: cumulative oracle g00=0.318, g10=0.208 (из CL-03).

Ожидаемое время: ~40 мин (оба конфига).

Запуск:
    .venv\\Scripts\\python.exe -u -m experiments.cl_full_pipeline --device cuda
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from network.acm_snn import ACMSNNNetwork
from data.poisson_encoder import PoissonEncoder
from data.mnist_split import SplitMNIST

N_TASKS     = 5
T_WINDOW_MS = 200.0    # routing окно (CL-09)
T_DECODE_MS = 200.0    # окно spike-counts для декодера (то же окно)
N_BANK      = 20       # образцов для gradient-банка (на задачу)
N_DECODER   = 50       # образцов для обучения декодера (на задачу)
N_TEST      = 20       # test-образцов на задачу (K_max прогонов каждый)
K_TEST      = [1, 3, 5]  # значения K; все считаются за ОДИН проход K_max
SEED        = 42
RATE_MIN    = 10.0
RATE_MAX    = 115.0

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0},
}
TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}
# Cumulative oracle из CL-03 (10-class accuracy без routing)
CUMUL_ORACLE = {"g00": 0.318, "g10": 0.208}


# ── State loading ─────────────────────────────────────────────────────────────

def load_t4_state(model: ACMSNNNetwork, config_dir: str, device: str) -> bool:
    pt    = RESULTS_DIR / config_dir / "task_4_state.pt"
    json_ = RESULTS_DIR / config_dir / "task_4_state.json"
    if pt.exists():
        data = torch.load(pt, map_location="cpu", weights_only=True)
    elif json_.exists():
        with open(json_) as f:
            blob = json.load(f)
        data = blob.get("data", {})
    else:
        return False
    sd = model.state_dict()
    sd_new = {}
    for k, ref_t in sd.items():
        v = data.get(k, ref_t)
        if not isinstance(v, torch.Tensor):
            v = torch.tensor(v, dtype=ref_t.dtype)
        sd_new[k] = v.to(dtype=ref_t.dtype, device=device)
    model.load_state_dict(sd_new, strict=True)
    return True


# ── Single-image forward ──────────────────────────────────────────────────────

def collect_dca_and_counts(model: ACMSNNNetwork,
                           encoder: PoissonEncoder,
                           image: torch.Tensor,
                           device: str,
                           dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Mode B: сброс Ca → прогон образца → (dCa за T_WINDOW, counts за T_DECODE).

    Оба окна запускаются одновременно (max длина = max(T_WINDOW, T_DECODE)).
    """
    model.reset()
    ca_before = model.astrocytes.ca.detach().cpu().numpy().copy()

    n_window = int(round(T_WINDOW_MS / dt))
    n_decode = int(round(T_DECODE_MS / dt))
    n_steps  = max(n_window, n_decode)
    T_total  = n_steps * dt

    spikes_in = encoder.encode(image.float(), T_ms=T_total).to(device)
    counts     = torch.zeros(model.exc_spikes_prev.shape,
                             dtype=torch.float32, device=device)
    ca_at_window = None

    with torch.no_grad():
        for t in range(n_steps):
            model.step(spikes_in[t], learn=False)
            if t < n_decode:
                counts += model.exc_spikes_prev.float()
            if t + 1 == n_window:
                ca_at_window = model.astrocytes.ca.detach().cpu().numpy().copy()

    if ca_at_window is None:
        ca_at_window = model.astrocytes.ca.detach().cpu().numpy().copy()

    dca    = ca_at_window - ca_before
    counts = counts.cpu().numpy()
    return dca, counts


# ── Gradient bank ─────────────────────────────────────────────────────────────

def build_grad_bank(model: ACMSNNNetwork, encoder: PoissonEncoder,
                    splits: SplitMNIST, device: str, dt: float) -> np.ndarray:
    print(f"  Gradient-банк (N_bank={N_BANK}/задачу)...", flush=True)
    bank = []
    for k in range(N_TASKS):
        train_imgs, _ = splits.get_train(k)
        deltas = []
        for i in range(min(N_BANK, len(train_imgs))):
            dca, _ = collect_dca_and_counts(model, encoder,
                                             train_imgs[i], device, dt)
            deltas.append(dca)
        bank.append(np.mean(deltas, axis=0).astype(np.float32))
    bank = np.array(bank)
    l2s = [np.linalg.norm(bank[i] - bank[j])
           for i in range(N_TASKS) for j in range(i + 1, N_TASKS)]
    print(f"    L2: мин={min(l2s):.3f}  макс={max(l2s):.3f}", flush=True)
    return bank


# ── Per-task decoders ─────────────────────────────────────────────────────────

def train_decoders(model: ACMSNNNetwork, encoder: PoissonEncoder,
                   splits: SplitMNIST, device: str, dt: float) -> dict:
    from sklearn.linear_model import LogisticRegression

    print(f"  Обучаю per-task декодеры (N_decoder={N_DECODER}/задачу)...",
          flush=True)
    decoders = {}
    for k in range(N_TASKS):
        train_imgs, train_labels = splits.get_train(k)
        X, y = [], []
        for i in range(min(N_DECODER, len(train_imgs))):
            _, counts = collect_dca_and_counts(model, encoder,
                                               train_imgs[i], device, dt)
            X.append(counts)
            y.append(int(train_labels[i]))
        clf = LogisticRegression(C=1.0, max_iter=1000, random_state=SEED)
        clf.fit(np.array(X), np.array(y))
        train_acc = clf.score(np.array(X), np.array(y))
        classes = TASK_CLASSES[k]
        print(f"    task {k} {classes}: train_acc={train_acc:.3f}  "
              f"classes={clf.classes_}", flush=True)
        decoders[k] = clf
    return decoders


# ── Full-pipeline test ────────────────────────────────────────────────────────

def run_pipeline_test_all_k(model: ACMSNNNetwork, encoder: PoissonEncoder,
                            splits: SplitMNIST, bank: np.ndarray,
                            decoders: dict, device: str, dt: float) -> dict:
    """Full-pipeline test для всех K_TEST за ОДИН проход K_max образцов.

    Для каждого test-образца i прогоняем K_max образцов (независимо, Ca reset
    перед каждым). Первый образец даёт counts для декодера. Для каждого K:
      query_K = mean(dCa[0..K-1])
      k_hat   = 1-NN(query_K, bank)
      correct = (k_hat == true_task) AND (decoder[k_hat].predict(counts[0]) == true_class)
    """
    K_max = max(K_TEST)

    routing_hits  = {K: np.zeros((N_TASKS, N_TEST), dtype=np.float32) for K in K_TEST}
    pipeline_hits = {K: np.zeros((N_TASKS, N_TEST), dtype=np.float32) for K in K_TEST}
    confusion     = {K: np.zeros((N_TASKS, N_TASKS), dtype=int)       for K in K_TEST}

    for true_task in range(N_TASKS):
        test_imgs, test_labels = splits.get_test(true_task)

        for i in range(N_TEST):
            dca_list, counts_first = [], None
            for ki in range(K_max):
                img_idx = (i * K_max + ki) % len(test_imgs)
                dca, cnt = collect_dca_and_counts(
                    model, encoder, test_imgs[img_idx], device, dt)
                dca_list.append(dca)
                if ki == 0:
                    counts_first = cnt

            true_class = int(test_labels[i])
            for K in K_TEST:
                query = np.mean(dca_list[:K], axis=0)
                dists = np.linalg.norm(bank - query[None, :], axis=1)
                k_hat = int(np.argmin(dists))
                confusion[K][true_task, k_hat] += 1
                routing_hits[K][true_task, i] = float(k_hat == true_task)
                pred_class = int(decoders[k_hat].predict(counts_first[None, :])[0])
                pipeline_hits[K][true_task, i] = float(pred_class == true_class)

        row = "  ".join(
            f"K={K}: r={routing_hits[K][true_task].mean()*100:.0f}%"
            f" p={pipeline_hits[K][true_task].mean()*100:.0f}%"
            for K in K_TEST)
        print(f"    task {true_task} {TASK_CLASSES[true_task]}: {row}", flush=True)

    results = {}
    for K in K_TEST:
        r_acc = float(routing_hits[K].mean())
        p_acc = float(pipeline_hits[K].mean())
        results[K] = {
            "K": K,
            "routing_accuracy":       r_acc,
            "full_pipeline_accuracy": p_acc,
            "n_total":                N_TEST * N_TASKS,
            "confusion_routing":      confusion[K].tolist(),
        }
    return results


# ── Config runner ─────────────────────────────────────────────────────────────

def run_config(config_key: str, device: str) -> dict:
    info       = CONFIGS[config_key]
    config_dir = info["dir"]
    gamma      = info["gamma"]

    print(f"\n{'='*60}")
    print(f"CONFIG {config_key}  (γ={gamma})")
    print(f"{'='*60}", flush=True)

    cfg_path = REPO_ROOT / "configs" / "cl_mnist_28_sweet.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"]     = device
    cfg["astrocytes"]["gamma"]   = gamma
    cfg["monitoring"]["enabled"] = False
    dt = float(cfg["simulation"]["dt"])

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()

    if not load_t4_state(model, config_dir, device):
        print("  [ERROR] task_4_state не найден")
        return {}

    splits  = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=SEED)
    encoder = PoissonEncoder(rate_min=RATE_MIN, rate_max=RATE_MAX, dt=dt)

    t0 = time.perf_counter()
    bank = build_grad_bank(model, encoder, splits, device, dt)
    print(f"  Банк: {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    t0 = time.perf_counter()
    decoders = train_decoders(model, encoder, splits, device, dt)
    print(f"  Декодеры: {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    print(f"\n  Full-pipeline test (N_test={N_TEST}/задачу, "
          f"K_max={max(K_TEST)}, один проход)...", flush=True)
    t0 = time.perf_counter()
    results_by_k = run_pipeline_test_all_k(model, encoder, splits, bank,
                                           decoders, device, dt)
    print(f"  Тест: {(time.perf_counter()-t0)/60:.1f} мин", flush=True)
    for K in K_TEST:
        r = results_by_k[K]
        print(f"  K={K}: routing={r['routing_accuracy']:.4f}  "
              f"pipeline={r['full_pipeline_accuracy']:.4f}", flush=True)

    return {"gamma": gamma, "by_K": results_by_k}


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PATCH-CL-11: Full-pipeline 10-class accuracy"
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="both", choices=["g00", "g10", "both"])
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] CUDA недоступна"); sys.exit(1)

    configs = ["g00", "g10"] if args.config == "both" else [args.config]

    all_results: dict = {}
    for ck in configs:
        if not (RESULTS_DIR / CONFIGS[ck]["dir"]).exists():
            print(f"[SKIP] {CONFIGS[ck]['dir']} не найдена"); continue
        all_results[ck] = run_config(ck, args.device)

    # ── Финальная таблица ─────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("ФИНАЛЬНОЕ СРАВНЕНИЕ (все метрики — 10-class accuracy)")
    print("=" * 65)
    print(f"  {'Config':<6} {'K':<4} {'Routing':<12} {'Full-pipeline':<16} "
          f"{'Cumul oracle':<14} {'Gain'}")
    print("  " + "-" * 60)

    for ck, res in all_results.items():
        cumul = CUMUL_ORACLE.get(ck, "?")
        for K, kres in res.get("by_K", {}).items():
            r_acc = kres["routing_accuracy"]
            p_acc = kres["full_pipeline_accuracy"]
            gain  = f"{p_acc/cumul:.2f}×" if isinstance(cumul, float) else "?"
            print(f"  {ck:<6} {K:<4} {r_acc:<12.4f} {p_acc:<16.4f} "
                  f"{cumul:<14} {gain}")

    print()
    print(f"  Случайный уровень (10 классов): 0.100")
    print(f"  Cumulative oracle:  g00=0.318  g10=0.208  (CL-03)")
    print()
    print("  ИНТЕРПРЕТАЦИЯ:")
    print("  - full-pipeline >> cumul oracle → Ca-routing даёт реальное")
    print("    преимущество на одной метрике.")
    print("  - K=3 >> K=1 → накопление K независимых образцов улучшает routing.")
    print("  - g00 ≈ g10 → преимущество от Ca-слоя, не от модуляции γ.")

    out_path = RESULTS_DIR / "cl_full_pipeline.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"cumul_oracle": CUMUL_ORACLE,
                   "results": all_results}, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")


if __name__ == "__main__":
    main()
