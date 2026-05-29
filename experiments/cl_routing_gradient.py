"""PATCH-CL-09: Gradient Ca routing honesty test.

Гипотеза: маршрутизация по dCa/dt (изменению Ca за короткое окно)
работает быстрее, чем по абсолютному Ca, потому что
  dCa/dt ≈ α * domain_activity(текущий образец)
и отражает текущий входной паттерн за ~τ_m ≈ 10-20 мс, а не за τ_Ca = 3000 мс.

Дизайн:
  1. Строится gradient-банк: для каждой задачи k запустить N_BANK образцов из
     ca_base, записать delta_Ca = Ca[T_window] - Ca[0]. Банк = mean per task.
  2. Honesty-тест: как в CL-08, но:
     - Режим B (reset): delta_Ca = Ca[T_window] - ca_base → route_1nn(delta_Ca, grad_bank)
     - Режим A (t4-контекст): delta_Ca = Ca[T_window] - Ca[0 after t4 restore]
  3. Также параллельно считается "плоский" routing (абсолютный Ca) для сравнения.

Ожидаемое время: ~35 мин (оба конфига, GPU).

Запуск:
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_gradient --device cuda
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_gradient --device cuda --t-window-ms 100
    .venv\\Scripts\\python.exe -u -m experiments.cl_routing_gradient --device cpu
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

T_WINDOW_MS    = 200.0   # окно для градиента (мс); override --t-window-ms
N_BANK         = 20      # образцов на задачу для построения банка
N_TEST         = 20      # образцов на задачу для теста
N_TASKS        = 5
SEED           = 42
RATE_MIN       = 10.0
RATE_MAX       = 115.0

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


def load_abs_bank(config_dir: str) -> np.ndarray:
    """Абсолютный Ca-банк из per_domain.json (для сравнения)."""
    bank = []
    for k in range(N_TASKS):
        p = RESULTS_DIR / config_dir / f"task_{k}_per_domain.json"
        with open(p) as f:
            blob = json.load(f)
        bank.append(np.array(blob["data"]["per_domain"]["ca"], dtype=np.float32))
    return np.array(bank)  # (5, 196)


def load_task_state(model: ACMSNNNetwork, config_dir: str,
                    task_k: int, device: str) -> bool:
    """Загрузить task_k_state (.pt предпочтительно, иначе .json)."""
    pt_path   = RESULTS_DIR / config_dir / f"task_{task_k}_state.pt"
    json_path = RESULTS_DIR / config_dir / f"task_{task_k}_state.json"
    if pt_path.exists():
        print(f"      (.pt)", end=" ", flush=True)
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
    elif json_path.exists():
        print(f"      (.json, медленно ~10с)", end=" ", flush=True)
        with open(json_path) as f:
            blob = json.load(f)
        data = blob.get("data", {})
    else:
        return False
    sd_ref  = model.state_dict()
    sd_load = {}
    for k, ref_t in sd_ref.items():
        v = data[k] if k in data else ref_t
        if not isinstance(v, torch.Tensor):
            v = torch.tensor(v, dtype=ref_t.dtype)
        sd_load[k] = v.to(dtype=ref_t.dtype, device=device)
    model.load_state_dict(sd_load, strict=True)
    return True


def load_t4_state(model: ACMSNNNetwork, config_dir: str, device: str) -> bool:
    pt_path   = RESULTS_DIR / config_dir / "task_4_state.pt"
    json_path = RESULTS_DIR / config_dir / "task_4_state.json"
    if pt_path.exists():
        data = torch.load(pt_path, map_location="cpu", weights_only=True)
    elif json_path.exists():
        with open(json_path) as f:
            blob = json.load(f)
        data = blob.get("data", {})
    else:
        return False
    sd_ref  = model.state_dict()
    sd_load = {}
    for k, ref_t in sd_ref.items():
        v = data[k] if k in data else ref_t
        if not isinstance(v, torch.Tensor):
            v = torch.tensor(v, dtype=ref_t.dtype)
        sd_load[k] = v.to(dtype=ref_t.dtype, device=device)
    model.load_state_dict(sd_load, strict=True)
    return True


def snapshot_ca(model: ACMSNNNetwork) -> torch.Tensor:
    return model.astrocytes.ca.detach().clone()


def restore_ca_a_astro(model: ACMSNNNetwork, snap_ca: torch.Tensor,
                       snap_a: torch.Tensor) -> None:
    model.astrocytes.ca.copy_(snap_ca)
    model.astrocytes.a_astro.copy_(snap_a)


# ── Gradient bank ─────────────────────────────────────────────────────────────

def build_grad_bank(model: ACMSNNNetwork,
                    encoder: PoissonEncoder,
                    splits: SplitMNIST,
                    device: str,
                    dt: float,
                    config_dir: str = "",
                    per_task_state: bool = False) -> np.ndarray:
    """Построить gradient-банк из ca_base.

    per_task_state=False (default):
        Веса берутся из текущего состояния модели (task_4_state).
        Отвечает на вопрос: «Различает ли финальная сеть задачи по dCa?»

    per_task_state=True:
        Для задачи k загружаются веса task_k_state перед сбором банка.
        Отвечает на вопрос: «Какими были task-специфичные dCa во время обучения?»
        Требует task_k_state.pt (или .json) для k=0..4.
    """
    n_steps = int(round(T_WINDOW_MS / dt))
    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED + 99)

    mode_label = "per-task weights" if per_task_state else "task_4 weights"
    bank = []
    print(f"  Строю gradient-банк (T_window={T_WINDOW_MS:.0f}ms, "
          f"N_bank={N_BANK}/задачу, {mode_label})...", flush=True)
    for k in range(N_TASKS):
        if per_task_state:
            print(f"    task {k}: загружаю task_{k}_state...", end=" ", flush=True)
            ok = load_task_state(model, config_dir, k, device)
            if not ok:
                print(f"[ERROR] task_{k}_state не найден, пропускаю", flush=True)
                bank.append(np.zeros(196, dtype=np.float32))
                continue
            print(f"loaded", flush=True)

        train_imgs, _ = splits.get_train(k)
        deltas = []
        for si in range(min(N_BANK, len(train_imgs))):
            model.reset()
            ca0 = snapshot_ca(model).cpu().numpy()
            img = train_imgs[si].float()
            spikes = encoder.encode(img, T_ms=T_WINDOW_MS, generator=rng).to(device)
            with torch.no_grad():
                for t in range(n_steps):
                    model.step(spikes[t], learn=False)
            ca1 = model.astrocytes.ca.detach().cpu().numpy()
            deltas.append(ca1 - ca0)
        mean_delta = np.mean(deltas, axis=0).astype(np.float32)
        bank.append(mean_delta)
        print(f"    task {k} {TASK_CLASSES[k]}: "
              f"delta_Ca mean={mean_delta.mean():.4f} "
              f"std={mean_delta.std():.4f} "
              f"max={mean_delta.max():.4f}", flush=True)
    bank = np.array(bank)  # (5, 196)
    print(f"  Банк L2-матрица:")
    for i in range(N_TASKS):
        row = "  ".join(f"{np.linalg.norm(bank[i]-bank[j]):.3f}" for j in range(N_TASKS))
        print(f"    t{i}: {row}", flush=True)
    return bank


# ── Test loop ─────────────────────────────────────────────────────────────────

def run_test(model: ACMSNNNetwork,
             encoder: PoissonEncoder,
             splits: SplitMNIST,
             grad_bank: np.ndarray,
             abs_bank: np.ndarray,
             mode: str,
             device: str,
             dt: float,
             t4_ca_snap: torch.Tensor | None,
             t4_a_snap:  torch.Tensor | None) -> dict:
    """Прогнать тест.

    mode A: восстанавливаем Ca/a_astro из t4 перед каждым образцом.
    mode B: полный reset (Ca → ca_base).

    Метрики на каждом образце:
      - gradient routing: 1-NN по delta_Ca = Ca[T_window] - Ca[0]
      - absolute routing: 1-NN по Ca[T_window] (как в CL-08, но короткое окно)
    """
    n_steps = int(round(T_WINDOW_MS / dt))
    rng = torch.Generator(device="cpu")
    rng.manual_seed(SEED + 77)

    grad_hits = np.zeros((N_TASKS, N_TEST), dtype=np.float32)
    abs_hits  = np.zeros((N_TASKS, N_TEST), dtype=np.float32)

    for task_k in range(N_TASKS):
        test_imgs, _ = splits.get_test(task_k)
        n_use = min(N_TEST, len(test_imgs))
        for si in range(n_use):
            if mode == "A":
                model.reset()
                assert t4_ca_snap is not None and t4_a_snap is not None
                restore_ca_a_astro(model, t4_ca_snap, t4_a_snap)
            else:
                model.reset()

            ca_start = snapshot_ca(model).cpu().numpy()

            img = test_imgs[si].float()
            spikes = encoder.encode(img, T_ms=T_WINDOW_MS, generator=rng).to(device)
            with torch.no_grad():
                for t in range(n_steps):
                    model.step(spikes[t], learn=False)

            ca_end = model.astrocytes.ca.detach().cpu().numpy()
            delta_ca = ca_end - ca_start

            grad_pred = route_1nn(delta_ca, grad_bank)
            abs_pred  = route_1nn(ca_end,   abs_bank)

            grad_hits[task_k, si] = 1.0 if grad_pred == task_k else 0.0
            abs_hits[task_k, si]  = 1.0 if abs_pred  == task_k else 0.0

        g_acc = grad_hits[task_k, :n_use].mean() * 100
        a_acc = abs_hits[task_k, :n_use].mean() * 100
        print(f"    [mode {mode}] task {task_k} {TASK_CLASSES[task_k]}: "
              f"grad={g_acc:.1f}%  abs@{T_WINDOW_MS:.0f}ms={a_acc:.1f}%", flush=True)

    grad_acc = grad_hits.mean(axis=1)  # (5,) per-task
    abs_acc  = abs_hits.mean(axis=1)

    return {
        "mode": mode,
        "T_window_ms": T_WINDOW_MS,
        "grad_acc_per_task": grad_acc.tolist(),
        "grad_acc_overall": float(grad_acc.mean()),
        "abs_acc_per_task": abs_acc.tolist(),
        "abs_acc_overall": float(abs_acc.mean()),
    }


# ── Config runner ─────────────────────────────────────────────────────────────

def run_config(config_key: str, device: str,
               per_task_state: bool = False,
               random_weights: bool = False) -> dict:
    info       = CONFIGS[config_key]
    config_dir = info["dir"]
    gamma      = info["gamma"]

    print(f"\n{'='*62}")
    print(f"CONFIG {config_key}  (γ={gamma})")
    print(f"{'='*62}", flush=True)

    cfg_path = REPO_ROOT / "configs" / "cl_mnist_28_sweet.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    cfg["runtime"]["device"]      = device
    cfg["astrocytes"]["gamma"]    = gamma
    cfg["monitoring"]["enabled"]  = False
    dt = float(cfg["simulation"]["dt"])

    torch.manual_seed(SEED)
    model = ACMSNNNetwork(cfg).to(device)
    model.eval()

    splits  = SplitMNIST(n_train_per_task=1000, n_test_per_task=200, seed=SEED)
    encoder = PoissonEncoder(rate_min=RATE_MIN, rate_max=RATE_MAX, dt=dt)

    abs_bank = load_abs_bank(config_dir)
    print(f"  Абс. банк Ca (CL-08): means=" +
          str([round(float(abs_bank[k].mean()), 4) for k in range(N_TASKS)]), flush=True)

    # Загружаем task_4_state если не контрольный эксперимент.
    if random_weights:
        print(f"  [CONTROL] Веса не загружаются — случайная инициализация.", flush=True)
        t4_loaded  = False
        t4_ca_snap = None
        t4_a_snap  = None
    else:
        t4_loaded = load_t4_state(model, config_dir, device)
        t4_ca_snap = model.astrocytes.ca.detach().clone() if t4_loaded else None
        t4_a_snap  = model.astrocytes.a_astro.detach().clone() if t4_loaded else None
        if t4_ca_snap is not None:
            print(f"  t4: ca_mean={t4_ca_snap.mean():.4f}", flush=True)

    # Построение gradient-банка.
    # per_task_state=False: используем текущие (task_4) веса для всех задач.
    # per_task_state=True:  для задачи k загружаем task_k_state (веса на момент
    #   обучения task k), затем после банка перезагружаем task_4_state для теста.
    t0 = time.perf_counter()
    grad_bank = build_grad_bank(model, encoder, splits, device, dt,
                                config_dir=config_dir,
                                per_task_state=per_task_state)
    print(f"  Банк построен за {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    if per_task_state:
        # После per-task банка перезагружаем финальные веса для тестирования.
        print(f"  Перезагружаю task_4_state для теста...", end=" ", flush=True)
        load_t4_state(model, config_dir, device)
        print("OK", flush=True)

    results = {}

    if not random_weights:
        print(f"\n  Mode A: t4-контекст + gradient routing")
        t0 = time.perf_counter()
        results["A"] = run_test(model, encoder, splits, grad_bank, abs_bank,
                                "A", device, dt, t4_ca_snap, t4_a_snap)
        print(f"  Mode A завершён за {(time.perf_counter()-t0)/60:.1f} мин", flush=True)
    else:
        print(f"\n  Mode A: пропущен (нет t4-состояния при random weights)", flush=True)

    print(f"\n  Mode B: reset + gradient routing")
    t0 = time.perf_counter()
    results["B"] = run_test(model, encoder, splits, grad_bank, abs_bank,
                            "B", device, dt, t4_ca_snap, t4_a_snap)
    print(f"  Mode B завершён за {(time.perf_counter()-t0)/60:.1f} мин", flush=True)

    return results


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    global T_WINDOW_MS, N_BANK, N_TEST
    parser = argparse.ArgumentParser(
        description="PATCH-CL-09: Gradient Ca routing honesty test"
    )
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--config", default="both", choices=["g00", "g10", "both"])
    parser.add_argument("--t-window-ms", type=float, default=None,
                        help=f"Override T_WINDOW_MS (default {T_WINDOW_MS}ms)")
    parser.add_argument("--n-bank", type=int, default=None,
                        help=f"Override N_BANK (default {N_BANK})")
    parser.add_argument("--n-test", type=int, default=None,
                        help=f"Override N_TEST (default {N_TEST})")
    parser.add_argument("--per-task-bank", action="store_true",
                        help="Строить банк с весами task_k_state (а не task_4). "
                             "Требует task_k_state.pt или .json для k=0..4. "
                             "Сохраняет в cl_routing_gradient_per_task.json.")
    parser.add_argument("--random-weights", action="store_true",
                        help="Контрольный эксперимент: НЕ загружать обученные веса. "
                             "Банк и тест строятся на случайно инициализированной сети. "
                             "Показывает, сколько routing-информации исходит от энкодера "
                             "vs обученных E→E весов. "
                             "Сохраняет в cl_routing_gradient_random.json.")
    args = parser.parse_args()
    if args.t_window_ms is not None:
        T_WINDOW_MS = args.t_window_ms
        print(f"[INFO] T_WINDOW_MS → {T_WINDOW_MS:.0f} ms")
    if args.n_bank is not None:
        N_BANK = args.n_bank
        print(f"[INFO] N_BANK → {N_BANK}")
    if args.n_test is not None:
        N_TEST = args.n_test
        print(f"[INFO] N_TEST → {N_TEST}")

    if args.device == "cuda" and not torch.cuda.is_available():
        print("[ERROR] CUDA недоступна")
        sys.exit(1)

    configs = ["g00", "g10"] if args.config == "both" else [args.config]

    if args.per_task_bank:
        print("[INFO] Режим: per-task bank (task_k_state для задачи k)")
    if args.random_weights:
        print("[INFO] Режим: КОНТРОЛЬ — случайные веса (encoder baseline)")

    all_results: dict = {}
    for ck in configs:
        if not (RESULTS_DIR / CONFIGS[ck]["dir"]).exists():
            print(f"[SKIP] {CONFIGS[ck]['dir']} не найдена")
            continue
        all_results[ck] = run_config(ck, args.device,
                                     per_task_state=args.per_task_bank,
                                     random_weights=args.random_weights)

    if args.random_weights:
        fname = "cl_routing_gradient_random.json"
    elif args.per_task_bank:
        fname = "cl_routing_gradient_per_task.json"
    else:
        fname = "cl_routing_gradient.json"
    out_path = RESULTS_DIR / fname
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved: {out_path}")

    print("\n" + "=" * 62)
    print("ИТОГ: gradient routing vs absolute routing")
    print("=" * 62)
    print(f"{'Конфиг':<8} {'Режим':<8} {'Метод':<10} "
          + "  ".join(f"t{k}" for k in range(N_TASKS))
          + "  overall")
    print("-" * 70)
    for ck, res in all_results.items():
        for mode, data in res.items():
            for method, key in [("gradient", "grad_acc_per_task"),
                                 (f"abs@{T_WINDOW_MS:.0f}ms", "abs_acc_per_task")]:
                accs = data[key]
                overall = data[key.replace("per_task", "overall")]
                row = "  ".join(f"{a*100:5.1f}%" for a in accs)
                print(f"{ck:<8} {mode:<8} {method:<10}  {row}  {overall*100:.1f}%")
    print()
    print("Если gradient >> abs → градиентный роутинг честнее (опознаёт по входу)")
    print("Если gradient ≈ abs → τ_Ca слишком мала, дельта тоже не информативна")


if __name__ == "__main__":
    main()
