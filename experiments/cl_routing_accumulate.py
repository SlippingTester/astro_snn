"""PATCH-CL-10: Accumulated gradient routing — routing accuracy vs K images.

Вопрос: как быстро растёт routing accuracy при накоплении K образцов подряд?

Дизайн:
  K изображений из одной задачи прогоняются последовательно без сброса Ca
  между ними. После K изображений вычисляется:
      delta_Ca_accum = Ca[после K образцов] - Ca[0]
      query = delta_Ca_accum / K   (нормализованный, для сравнения с банком)
  Routing = 1-NN(query, grad_bank), где банк из одиночных образцов (CL-09).

  Дополнительно: routing проверяется после каждого образца (кривая acc vs K).

  Запуск сравнивает trained (task_4_state) и random веса.

Ожидаемое время: ~25 мин (оба конфига × обе версии весов).

Запуск:
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_accumulate --device cuda
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_accumulate --device cpu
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

T_WINDOW_MS = 200.0          # мс на один образец
K_VALUES    = [1, 2, 3, 5, 10, 20]  # проверяемые значения K
N_BANK      = 50             # образцов для построения банка
N_SEQUENCES = 20             # независимых K-образцовых последовательностей/задачу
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


def load_task_state(model: ACMSNNNetwork, config_dir: str,
                    task_k: int, device: str) -> bool:
    pt   = RESULTS_DIR / config_dir / f"task_{task_k}_state.pt"
    json_ = RESULTS_DIR / config_dir / f"task_{task_k}_state.json"
    if pt.exists():
        data = torch.load(pt, map_location="cpu", weights_only=True)
    elif json_.exists():
        with open(json_) as f:
            blob = json.load(f)
        data = blob.get("data", {})
    else:
        return False
    sd_ref = model.state_dict()
    sd_load = {k: (data[k] if k in data else ref_t).to(dtype=ref_t.dtype, device=device)
               if isinstance(data.get(k, ref_t), torch.Tensor)
               else torch.tensor(data.get(k, ref_t.tolist()), dtype=ref_t.dtype).to(device)
               for k, ref_t in sd_ref.items()}
    model.load_state_dict(sd_load, strict=True)
    return True


def snapshot_ca(model: ACMSNNNetwork) -> np.ndarray:
    return model.astrocytes.ca.detach().cpu().numpy().copy()


def build_grad_bank(model: ACMSNNNetwork, encoder: PoissonEncoder,
                    splits: SplitMNIST, device: str, dt: float) -> np.ndarray:
    """Gradient банк из одиночных образцов (как в CL-09)."""
    n_steps = int(round(T_WINDOW_MS / dt))
    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED + 99)
    bank = []
    print(f"  Строю gradient-банк (T={T_WINDOW_MS:.0f}ms, N_bank={N_BANK})...",
          flush=True)
    for k in range(N_TASKS):
        train_imgs, _ = splits.get_train(k)
        deltas = []
        for si in range(min(N_BANK, len(train_imgs))):
            model.reset()
            ca0 = snapshot_ca(model)
            spikes = encoder.encode(train_imgs[si].float(),
                                    T_ms=T_WINDOW_MS, generator=rng).to(device)
            with torch.no_grad():
                for t in range(n_steps):
                    model.step(spikes[t], learn=False)
            deltas.append(snapshot_ca(model) - ca0)
        bank.append(np.mean(deltas, axis=0).astype(np.float32))
    bank = np.array(bank)
    print(f"  L2 мин/макс: {bank_l2_minmax(bank)}", flush=True)
    return bank


def bank_l2_minmax(bank: np.ndarray) -> str:
    dists = []
    for i in range(len(bank)):
        for j in range(i + 1, len(bank)):
            dists.append(np.linalg.norm(bank[i] - bank[j]))
    return f"{min(dists):.3f} / {max(dists):.3f}"


# ── K-accumulation test ───────────────────────────────────────────────────────

def run_accumulation_test(model: ACMSNNNetwork,
                          encoder: PoissonEncoder,
                          splits: SplitMNIST,
                          bank: np.ndarray,
                          device: str,
                          dt: float) -> dict:
    """Прогнать N_SEQUENCES последовательностей из K_max образцов на задачу.

    Для каждой последовательности: сбросить Ca, прогнать K_max образцов подряд,
    снимать routing accuracy после каждого образца.
    """
    K_max = max(K_VALUES)
    n_steps = int(round(T_WINDOW_MS / dt))
    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED + 55)

    # hits[task, seq, k_idx] — 0/1
    hits = np.zeros((N_TASKS, N_SEQUENCES, len(K_VALUES)), dtype=np.float32)

    for task_k in range(N_TASKS):
        test_imgs, _ = splits.get_test(task_k)

        for seq in range(N_SEQUENCES):
            model.reset()
            ca_start = snapshot_ca(model)
            ca_current = ca_start.copy()

            for img_i in range(K_max):
                img_idx = (seq * K_max + img_i) % len(test_imgs)
                spikes = encoder.encode(test_imgs[img_idx].float(),
                                        T_ms=T_WINDOW_MS, generator=rng).to(device)
                with torch.no_grad():
                    for t in range(n_steps):
                        model.step(spikes[t], learn=False)

                ca_current = snapshot_ca(model)
                delta_ca_accum = ca_current - ca_start
                k_so_far = img_i + 1

                # Нормализуем на K — сравниваем со single-image банком
                query = delta_ca_accum / k_so_far
                pred = route_1nn(query, bank)

                # Записываем для всех K_VALUES ≤ k_so_far
                for ki, kv in enumerate(K_VALUES):
                    if kv == k_so_far:
                        hits[task_k, seq, ki] = 1.0 if pred == task_k else 0.0

        # Вывод для каждой задачи при каждом K
        accs = [hits[task_k, :, ki].mean() * 100 for ki, _ in enumerate(K_VALUES)]
        k_strs = "  ".join(f"K={kv}:{a:.0f}%" for kv, a in zip(K_VALUES, accs))
        print(f"    task {task_k} {TASK_CLASSES[task_k]}: {k_strs}", flush=True)

    # Агрегация: acc_per_task_per_K, acc_overall_per_K
    acc_per_task = hits.mean(axis=1)   # (5, len(K_VALUES))
    acc_overall  = acc_per_task.mean(axis=0)  # (len(K_VALUES),)

    return {
        "K_values": K_VALUES,
        "acc_per_task": acc_per_task.tolist(),
        "acc_overall": acc_overall.tolist(),
    }


# ── Config runner ─────────────────────────────────────────────────────────────

def run_config(config_key: str, device: str,
               random_weights: bool = False) -> dict:
    info       = CONFIGS[config_key]
    config_dir = info["dir"]
    gamma      = info["gamma"]

    label = "random" if random_weights else "trained"
    print(f"\n{'='*62}")
    print(f"CONFIG {config_key}  (γ={gamma}, веса={label})")
    print(f"{'='*62}", flush=True)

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
        load_task_state(model, config_dir, 4, device)
        print(f"  Загружены обученные веса (task_4_state)", flush=True)
    else:
        print(f"  [КОНТРОЛЬ] Случайные веса", flush=True)

    t0 = time.perf_counter()
    bank = build_grad_bank(model, encoder, splits, device, dt)
    print(f"  Банк построен за {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    if not random_weights:
        # Перезагружаем после построения банка (model.reset() не трогает веса,
        # но на всякий случай — согласованность гарантирована)
        load_task_state(model, config_dir, 4, device)

    print(f"\n  Accumulation test (K={K_VALUES}, N_seq={N_SEQUENCES}/задачу)...")
    t0 = time.perf_counter()
    result = run_accumulation_test(model, encoder, splits, bank, device, dt)
    print(f"  Тест завершён за {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    return result


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="PATCH-CL-10: Accumulated gradient routing vs K images"
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="both", choices=["g00", "g10", "both"])
    parser.add_argument("--include-random", action="store_true",
                        help="Также запустить контрольный вариант со случайными весами")
    args = parser.parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] CUDA недоступна")
        sys.exit(1)

    configs = ["g00", "g10"] if args.config == "both" else [args.config]

    all_results: dict = {}
    for ck in configs:
        if not (RESULTS_DIR / CONFIGS[ck]["dir"]).exists():
            print(f"[SKIP] {CONFIGS[ck]['dir']} не найдена")
            continue
        all_results[ck] = {"trained": run_config(ck, args.device, random_weights=False)}
        if args.include_random:
            all_results[ck]["random"] = run_config(ck, args.device, random_weights=True)

    out_path = RESULTS_DIR / "cl_routing_accumulate.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")

    # ── Итоговая таблица ──────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("ИТОГ: acc_overall vs K images")
    print("=" * 62)
    header = "Config    Веса    " + "  ".join(f"K={kv:>2}" for kv in K_VALUES)
    print(header)
    print("-" * len(header))
    for ck, res in all_results.items():
        for weight_type, data in res.items():
            accs = data["acc_overall"]
            row = "  ".join(f"{a*100:5.1f}%" for a in accs)
            print(f"{ck:<10}{weight_type:<8}  {row}")
    print()
    # Найти K при котором trained впервые превышает пороги
    for ck, res in all_results.items():
        data = res.get("trained", {})
        accs = data.get("acc_overall", [])
        kvs  = data.get("K_values", K_VALUES)
        for thresh in [0.70, 0.80, 0.90]:
            k_thresh = next((kvs[i] for i, a in enumerate(accs) if a >= thresh), None)
            print(f"  {ck} trained: acc≥{thresh*100:.0f}% при K≥{k_thresh}")
    print()
    print("  Сравни trained vs random чтобы оценить вклад STDP при накоплении.")


if __name__ == "__main__":
    main()
