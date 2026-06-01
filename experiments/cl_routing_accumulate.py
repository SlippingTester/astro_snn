"""PATCH-CL-10: Accumulated gradient routing — routing accuracy vs K images.

Вопрос: как быстро растёт routing accuracy при усреднении K независимых замеров?

Дизайн (ПРАВИЛЬНЫЙ — независимые усреднения):
  Для K образцов: сбрасываем Ca ПЕРЕД КАЖДЫМ образцом, вычисляем delta_Ca,
  берём mean(K delta_Ca). Это снижение дисперсии через усреднение независимых
  наблюдений, а не последовательное накопление (которое ломается при K>>1
  из-за насыщения Ca).

  query_K = mean(delta_Ca_1, ..., delta_Ca_K)
  pred    = 1-NN(query_K, bank)

  Банк строится тем же образом (независимые одиночные delta_Ca).
  Правило согласованности: банк и тест — одни веса.

Параметры по умолчанию (быстрый прогон ~30 мин):
  K_VALUES = [1, 2, 3, 5, 7, 10], N_BANK = 20, N_SEQ = 5, T_window = 200ms

Запуск:
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_accumulate --device cuda
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_accumulate --device cuda --include-random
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

# ── Параметры ────────────────────────────────────────────────────────────────

T_WINDOW_MS = 200.0
K_VALUES    = [1, 2, 3, 5, 7, 10]
N_BANK      = 20    # образцов для банка (на задачу)
N_SEQ       = 5     # независимых K-наборов для теста (на задачу)
N_TASKS     = 5
SEED        = 42
RATE_MIN    = 10.0
RATE_MAX    = 115.0

RESULTS_DIR = REPO_ROOT / "results" / "etap_cl"
CONFIGS = {
    "g00": {"dir": "cl_full_g00", "gamma": 0.0},
    "g10": {"dir": "cl_full_g10", "gamma": 1.0},
}
TASK_CLASSES = {0: (0, 1), 1: (2, 3), 2: (4, 5), 3: (6, 7), 4: (8, 9)}


# ── Helpers ──────────────────────────────────────────────────────────────────

def route_1nn(vec: np.ndarray, bank: np.ndarray) -> int:
    dists = np.linalg.norm(bank - vec[None, :], axis=1)
    return int(np.argmin(dists))


def load_task4_state(model: ACMSNNNetwork, config_dir: str, device: str) -> bool:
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
    sd_ref = model.state_dict()
    sd_load = {}
    for k, ref_t in sd_ref.items():
        v = data.get(k, ref_t)
        if not isinstance(v, torch.Tensor):
            v = torch.tensor(v, dtype=ref_t.dtype)
        sd_load[k] = v.to(dtype=ref_t.dtype, device=device)
    model.load_state_dict(sd_load, strict=True)
    return True


def snapshot_ca(model: ACMSNNNetwork) -> np.ndarray:
    return model.astrocytes.ca.detach().cpu().numpy().copy()


def single_image_delta_ca(model: ACMSNNNetwork, encoder: PoissonEncoder,
                           img: torch.Tensor, device: str, dt: float,
                           rng: torch.Generator) -> np.ndarray:
    """Сброс Ca + прогон одного образца → delta_Ca."""
    n_steps = int(round(T_WINDOW_MS / dt))
    model.reset()
    ca0 = snapshot_ca(model)
    spikes = encoder.encode(img.float(), T_ms=T_WINDOW_MS,
                            generator=rng).to(device)
    with torch.no_grad():
        for t in range(n_steps):
            model.step(spikes[t], learn=False)
    return snapshot_ca(model) - ca0


# ── Bank ─────────────────────────────────────────────────────────────────────

def build_grad_bank(model: ACMSNNNetwork, encoder: PoissonEncoder,
                    splits: SplitMNIST, device: str, dt: float) -> np.ndarray:
    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED + 99)
    bank = []
    print(f"  Строю банк (T={T_WINDOW_MS:.0f}ms, N_bank={N_BANK}/задачу)...",
          flush=True)
    for k in range(N_TASKS):
        train_imgs, _ = splits.get_train(k)
        deltas = [single_image_delta_ca(model, encoder,
                                        train_imgs[si], device, dt, rng)
                  for si in range(min(N_BANK, len(train_imgs)))]
        bank.append(np.mean(deltas, axis=0).astype(np.float32))
    bank_arr = np.array(bank)
    l2s = [np.linalg.norm(bank_arr[i] - bank_arr[j])
           for i in range(N_TASKS) for j in range(i + 1, N_TASKS)]
    print(f"  Банк L2: мин={min(l2s):.3f}  макс={max(l2s):.3f}", flush=True)
    return bank_arr


# ── Accumulation test ─────────────────────────────────────────────────────────

def run_accumulation_test(model: ACMSNNNetwork, encoder: PoissonEncoder,
                          splits: SplitMNIST, bank: np.ndarray,
                          device: str, dt: float) -> dict:
    """Для каждой задачи: N_SEQ наборов по K_max независимых образцов.

    Для каждого набора (seq):
      - собираем K_max независимых delta_Ca (Ca сбрасывается перед каждым)
      - для каждого K in K_VALUES: query = mean(первых K delta_Ca) → routing
    """
    K_max = max(K_VALUES)
    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED + 77)

    # hits[task, seq, k_idx]
    hits = np.zeros((N_TASKS, N_SEQ, len(K_VALUES)), dtype=np.float32)

    for task_k in range(N_TASKS):
        test_imgs, _ = splits.get_test(task_k)

        for seq in range(N_SEQ):
            # K_max независимых delta_Ca
            deltas = []
            for i in range(K_max):
                img_idx = (seq * K_max + i) % len(test_imgs)
                deltas.append(
                    single_image_delta_ca(model, encoder,
                                          test_imgs[img_idx], device, dt, rng)
                )

            # Routing для каждого K
            for ki, kv in enumerate(K_VALUES):
                query = np.mean(deltas[:kv], axis=0)
                pred  = route_1nn(query, bank)
                hits[task_k, seq, ki] = 1.0 if pred == task_k else 0.0

        accs = hits[task_k, :, :].mean(axis=0) * 100
        k_strs = "  ".join(f"K={kv}:{a:.0f}%" for kv, a in zip(K_VALUES, accs))
        print(f"    task {task_k} {TASK_CLASSES[task_k]}: {k_strs}", flush=True)

    acc_per_task = hits.mean(axis=1)             # (N_TASKS, len(K_VALUES))
    acc_overall  = acc_per_task.mean(axis=0)     # (len(K_VALUES),)
    return {
        "K_values":      K_VALUES,
        "acc_per_task":  acc_per_task.tolist(),
        "acc_overall":   acc_overall.tolist(),
    }


# ── Config runner ─────────────────────────────────────────────────────────────

def run_config(config_key: str, device: str,
               random_weights: bool = False) -> dict:
    info       = CONFIGS[config_key]
    config_dir = info["dir"]
    gamma      = info["gamma"]
    label      = "random" if random_weights else "trained"

    print(f"\n{'='*58}")
    print(f"CONFIG {config_key}  (γ={gamma}, веса={label})")
    print(f"{'='*58}", flush=True)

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

    splits  = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=SEED)
    encoder = PoissonEncoder(rate_min=RATE_MIN, rate_max=RATE_MAX, dt=dt)

    if not random_weights:
        load_task4_state(model, config_dir, device)
        print(f"  Веса: task_4_state", flush=True)
    else:
        print(f"  Веса: случайные (encoder baseline)", flush=True)

    t0 = time.perf_counter()
    bank = build_grad_bank(model, encoder, splits, device, dt)
    print(f"  Банк: {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    print(f"\n  Тест (K={K_VALUES}, N_seq={N_SEQ}/задачу)...", flush=True)
    t0 = time.perf_counter()
    result = run_accumulation_test(model, encoder, splits, bank, device, dt)
    print(f"  Тест: {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    global K_VALUES, N_BANK, N_SEQ
    parser = argparse.ArgumentParser(
        description="PATCH-CL-10: acc vs K independent images"
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="both", choices=["g00", "g10", "both"])
    parser.add_argument("--include-random", action="store_true",
                        help="Добавить контрольный прогон со случайными весами")
    parser.add_argument("--k-max", type=int, default=None,
                        help="Максимальное K (override)")
    parser.add_argument("--n-seq", type=int, default=None,
                        help=f"Число последовательностей/задачу (default {N_SEQ})")
    parser.add_argument("--n-bank", type=int, default=None,
                        help=f"Образцов для банка (default {N_BANK})")
    args = parser.parse_args()

    if args.k_max is not None:
        K_VALUES = [k for k in K_VALUES if k <= args.k_max]
        if args.k_max not in K_VALUES:
            K_VALUES.append(args.k_max)
        K_VALUES = sorted(set(K_VALUES))
        print(f"[INFO] K_VALUES → {K_VALUES}")
    if args.n_seq is not None:
        N_SEQ = args.n_seq
        print(f"[INFO] N_SEQ → {N_SEQ}")
    if args.n_bank is not None:
        N_BANK = args.n_bank
        print(f"[INFO] N_BANK → {N_BANK}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] CUDA недоступна"); sys.exit(1)

    configs = ["g00", "g10"] if args.config == "both" else [args.config]

    all_results: dict = {}
    for ck in configs:
        if not (RESULTS_DIR / CONFIGS[ck]["dir"]).exists():
            print(f"[SKIP] {CONFIGS[ck]['dir']} не найдена"); continue
        all_results[ck] = {"trained": run_config(ck, args.device)}
        if args.include_random:
            all_results[ck]["random"] = run_config(ck, args.device,
                                                   random_weights=True)

    out_path = RESULTS_DIR / "cl_routing_accumulate.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")

    # ── Итоговая таблица ──────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("ИТОГ: acc_overall vs K (независимые усреднения)")
    print("=" * 58)
    k_header = "  ".join(f"K={kv:>2}" for kv in K_VALUES)
    print(f"{'Config':<6} {'Веса':<8}  {k_header}")
    print("-" * 58)
    for ck, res in all_results.items():
        for wt, data in res.items():
            accs = data["acc_overall"]
            row  = "  ".join(f"{a*100:5.1f}%" for a in accs)
            print(f"{ck:<6} {wt:<8}  {row}")

    print()
    for ck, res in all_results.items():
        data = res.get("trained", {})
        accs = data.get("acc_overall", [])
        kvs  = data.get("K_values", K_VALUES)
        for thresh in [0.70, 0.80, 0.90]:
            k_t = next((kvs[i] for i, a in enumerate(accs) if a >= thresh), None)
            print(f"  {ck} trained: acc≥{thresh*100:.0f}%  при K≥{k_t}")


if __name__ == "__main__":
    main()
